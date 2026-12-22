/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Test driver for the target-catalog LIT suite; prints parsed configs
// deterministically for FileCheck.

#include "TargetConfigHelper.h"
#include "Yaml/v2/TargetConfigV2.h"
#include "cudaq/Target/TargetCatalog.h"
#include "cudaq/Target/TargetConfig.h"
#include "cudaq/Target/TargetConfigYaml.h"
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

using namespace cudaq::config;

/// Render embedded newlines/backslashes visibly: one config field, one line.
static std::string escaped(const std::string &value) {
  std::string out;
  for (char c : value) {
    if (c == '\n')
      out += "\\n";
    else if (c == '\\')
      out += "\\\\";
    else if (c == '"')
      out += "\\\"";
    else
      out += c;
  }
  return out;
}

static std::string boolStr(bool value) { return value ? "true" : "false"; }

static void printField(const char *indent, const char *key,
                       const std::string &value) {
  if (!value.empty())
    std::cout << indent << key << ": " << escaped(value) << "\n";
}

// Elements are quoted so `["a,b"]` stays distinguishable from `["a", "b"]`.
static std::string listStr(const std::vector<std::string> &values) {
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i)
    out += (i ? ", \"" : "\"") + escaped(values[i]) + '"';
  return out + "]";
}

static void printList(const char *indent, const char *key,
                      const std::vector<std::string> &values) {
  if (!values.empty())
    std::cout << indent << key << ": " << listStr(values) << "\n";
}

static void printLowering(const char *, const InferredLowering &) {}

static void printLowering(const char *indent,
                          const CustomPipelineLowering &lowering) {
  printField(indent, "jit-high-level-pipeline", lowering.highLevelPipeline);
  printField(indent, "jit-mid-level-pipeline", lowering.midLevelPipeline);
  printField(indent, "jit-low-level-pipeline", lowering.lowLevelPipeline);
  printField(indent, "target-pass-pipeline", lowering.overridePassPipeline);
}

/// The flow-style YAML spelling of a value. Strings are quoted, as in
/// `listStr`.
static std::string flowValue(const rfl::Generic &value) {
  return std::visit(
      [](const auto &v) -> std::string {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::string>) {
          return '"' + escaped(v) + '"';
        } else if constexpr (std::is_same_v<T, bool>) {
          return boolStr(v);
        } else if constexpr (std::is_same_v<T, rfl::Generic::Array>) {
          std::string out = "[";
          for (std::size_t i = 0; i < v.size(); ++i)
            out += (i ? ", " : "") + flowValue(v[i]);
          return out + "]";
        } else if constexpr (std::is_same_v<T, rfl::Generic::Object>) {
          std::string out = "{";
          for (const auto &[key, field] : v)
            out += (out.size() > 1 ? ", " : "") + key + ": " + flowValue(field);
          return out + "}";
        } else if constexpr (std::is_same_v<T, std::nullopt_t>) {
          return "null";
        } else {
          std::ostringstream os;
          os << std::setprecision(std::numeric_limits<double>::max_digits10)
             << v;
          return os.str();
        }
      },
      value.variant());
}

/// Prints a mapping in block style, one key per line. Scalar strings are left
/// unquoted to match the rest of the output.
static void printYaml(const std::string &indent,
                      const rfl::Generic::Object &object) {
  for (const auto &[key, value] : object) {
    std::cout << indent << key << ":";
    if (const auto *nested =
            std::get_if<rfl::Generic::Object>(&value.variant())) {
      std::cout << "\n";
      printYaml(indent + "  ", *nested);
    } else if (const auto *str = std::get_if<std::string>(&value.variant())) {
      std::cout << " " << escaped(*str) << "\n";
    } else {
      std::cout << " " << flowValue(value) << "\n";
    }
  }
}

static void printStage(const CompilationStage &stage, const char *indent) {
  /// Get `::name` from a variant by delegating to inner variant `::name` field.
  const auto name = [](const auto &variant) {
    auto inner = [](const auto &v) -> const char * { return v.name; };
    return std::visit(inner, variant);
  };
  std::cout << indent
            << "stage: ir-output-profile=" << name(stage.irOutputProfile)
            << " lowering=" << name(stage.lowering) << "\n";
  const std::string nested = std::string(indent) + "  ";
  // Each profile prints as its YAML form. The profile name is already on the
  // stage line.
  std::visit(
      [&](const auto &p) {
        using P = std::decay_t<decltype(p)>;
        printYaml(nested,
                  rfl::to_generic<YamlProcessors>(v2::ProfileYaml<P>::from(p))
                      .to_object()
                      .value());
      },
      stage.irOutputProfile);
  std::visit([&](const auto &l) { printLowering(nested.c_str(), l); },
             stage.lowering);
}

static void printBackend(const BackendEndConfigEntry &backend,
                         const char *indent) {
  std::cout << indent
            << "gen-target-backend: " << boolStr(backend.GenTargetBackend)
            << "\n"
            << indent << "library-mode: " << boolStr(backend.LibraryMode)
            << "\n"
            << indent << "support-resource-counts: "
            << boolStr(backend.SupportResourceCounts) << "\n";
  for (const auto &stage : backend.CompileTarget.stages)
    printStage(stage, indent);
  printField(indent, "codegen-emission",
             backend.CompileTarget.codegen.emissionFormat);
  printField(indent, "post-codegen-passes",
             backend.CompileTarget.codegen.postCodegenPasses);
  printField(indent, "platform-library", backend.PlatformLibrary);
  printField(indent, "library-mode-execution-manager",
             backend.LibraryModeExecutionManager);
  printField(indent, "platform-qpu", backend.PlatformQpu);
  printList(indent, "preprocessor-defines", backend.PreprocessorDefines);
  printList(indent, "compiler-flags", backend.CompilerFlags);
  printList(indent, "link-libs", backend.LinkLibs);
  printList(indent, "plugin-libraries", backend.PluginLibraries);
  printList(indent, "linker-flags", backend.LinkerFlags);
  printList(indent, "nvqir-simulation-backend",
            backend.SimulationBackend.values);
  for (const auto &rule : backend.ConditionalBuildConfigs)
    std::cout << indent << "rule: if=" << escaped(rule.Condition)
              << " compiler-flag=" << escaped(rule.CompileFlag)
              << " link-flag=" << escaped(rule.LinkFlag) << "\n";
}

static void printConfig(const TargetConfig &config) {
  std::cout << "name: " << config.Name << "\n"
            << "description: " << escaped(config.Description) << "\n";
  printField("", "cudaq-version", config.CudaqVersion);
  printField("", "warning", config.WarningMsg);
  std::cout << "gpu-requirements: " << (config.GpuRequired ? "true" : "false")
            << "\n";
  for (const auto &arg : config.TargetArguments) {
    std::cout << "argument: " << arg.KeyName
              << " type=" << rfl::Reflector<ArgumentType>::from(arg.Type)
              << " required=" << (arg.IsRequired ? "true" : "false")
              << " platform-arg="
              << (arg.PlatformArgKey.empty() ? "-" : arg.PlatformArgKey)
              << "\n";
    if (!arg.HelpString.empty())
      std::cout << "  help-string: " << escaped(arg.HelpString) << "\n";
    for (const auto &arch : arg.MachineConfigs)
      std::cout << "  arch: " << arch.Name << " codegen-emission="
                << escaped(arch.Configuration.CodegenEmission)
                << " pattern=" << escaped(arch.MachinePattern)
                << " machines=" << listStr(arch.MachineNames) << "\n";
  }
  if (config.BackendConfig) {
    std::cout << "config:\n";
    printBackend(*config.BackendConfig, "  ");
  }
  for (const auto &entry : config.ConfigMap) {
    std::cout << "matrix-entry: " << entry.Name
              << " flags=" << static_cast<unsigned>(entry.Flags)
              << " default=" << boolStr(entry.Default) << "\n";
    printBackend(entry.Config, "  ");
  }
  printList("", "plugin-libraries", config.PluginLibraries);
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "usage: TargetCatalogTestDriver <parse|emit|codegen> "
                 "<config.yml> [--plugin-root <dir>] [key=value ...]\n";
    return 2;
  }
  const std::string mode = argv[1];
  const std::filesystem::path configPath = argv[2];
  std::filesystem::path pluginRoot;
  std::map<std::string, std::string> args;
  for (int i = 3; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--plugin-root" && i + 1 < argc) {
      pluginRoot = argv[++i];
      continue;
    }
    const auto eq = arg.find('=');
    if (eq == std::string::npos) {
      std::cerr << "error: expected key=value argument, got '" << arg << "'\n";
      return 2;
    }
    args[arg.substr(0, eq)] = arg.substr(eq + 1);
  }

  TargetConfig config;
  try {
    config = loadTargetConfig(configPath, pluginRoot);
  } catch (const std::exception &ex) {
    std::cerr << "error: " << ex.what() << "\n";
    return 1;
  }

  if (mode == "parse") {
    printConfig(config);
    return 0;
  }
  if (mode == "emit") {
    std::cout << processRuntimeArgs(config, args);
    return 0;
  }
  if (mode == "codegen") {
    std::cout << "codegen-emission: " << escaped(config.getCodeGenSpec(args))
              << "\n";
    return 0;
  }
  std::cerr << "error: unknown mode '" << mode << "'\n";
  return 2;
}
