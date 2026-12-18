/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "py_runtime_target.h"
#include "CompileTargetCaster.h"
#include "LinkedLibraryHolder.h"
#include "common/FmtCore.h"
#include "runtime/cudaq/platform/PyRuntimeEndpoint.h"
#include "cudaq/platform.h"
#include "cudaq/platform/qpu_utils.h"
#include "cudaq/runtime/logger/logger.h"
#include "cudaq/target_control.h"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <shared_mutex>

namespace {
using SetTargetCallbackFnTy = std::function<void(const cudaq::RuntimeTarget &)>;
// List of `set_target` callbacks to be executed during target changes.
// We use a string identifier for so that the subscriber can identify itself,
// e.g., to unsubscribe/replace the callback.
static std::unordered_map<std::string, SetTargetCallbackFnTy> g_callbacks;
static std::shared_mutex g_callbackMutex;
} // namespace

static void registerSetTargetCallback(
    std::function<void(const cudaq::RuntimeTarget &)> callback,
    const std::string &id) {
  CUDAQ_INFO("Register set_target callback with id '{}'.", id);
  std::unique_lock<std::shared_mutex> lock(g_callbackMutex);
  g_callbacks[id] = callback;
}

static void unregisterSetTargetCallback(const std::string &id) {
  CUDAQ_INFO("Unregister set_target callback with id '{}'.", id);
  std::unique_lock<std::shared_mutex> lock(g_callbackMutex);
  g_callbacks.erase(id);
}

static void onTargetChange(const cudaq::RuntimeTarget &newTarget) {
  std::shared_lock<std::shared_mutex> lock(g_callbackMutex);
  for (auto &[name, callback] : g_callbacks) {
    CUDAQ_INFO("Execute set target callback named '{}'", name);
    callback(newTarget);
  }
}

using namespace cudaq;

static std::map<std::string, std::string>
parseTargetKwArgs(const nanobind::kwargs &extraConfig) {
  if (extraConfig.contains("options"))
    throw std::runtime_error("The keyword `options` argument is not supported "
                             "in cudaq.set_target(). Please use the keyword "
                             "`option` in order to set the target options.");
  std::map<std::string, std::string> config;
  for (auto [key, value] : extraConfig) {
    std::string strValue = "";
    if (nanobind::isinstance<nanobind::bool_>(value))
      strValue = nanobind::cast<bool>(value) ? "true" : "false";
    else if (nanobind::isinstance<nanobind::str>(value))
      strValue = nanobind::cast<std::string>(value);
    else if (nanobind::isinstance<nanobind::int_>(value))
      strValue = std::to_string(nanobind::cast<std::int64_t>(value));
    else
      throw std::runtime_error(
          "QPU kwargs config value must be cast-able to a string.");

    // Ignore empty parameter values
    if (!strValue.empty())
      config.emplace(nanobind::cast<std::string>(key), strValue);
  }
  return config;
}

void cudaq::bindRuntimeTarget(nanobind::module_ &mod,
                              LinkedLibraryHolder &holder) {

  nanobind::enum_<simulation_precision>(
      mod, "SimulationPrecision",
      "Enumeration describing the precision of the underlying simulation.")
      .value("fp32", simulation_precision::fp32)
      .value("fp64", simulation_precision::fp64);

  nanobind::class_<cudaq::RuntimeTarget>(
      mod, "Target",
      "The `cudaq.Target` represents the underlying infrastructure that "
      "CUDA-Q kernels will execute on. Instances of `cudaq.Target` describe "
      "what simulator they may leverage, the quantum_platform required for "
      "execution, and a description for the target.")
      .def_ro("name", &cudaq::RuntimeTarget::name,
              "The name of the `cudaq.Target`.")
      .def_ro("simulator", &cudaq::RuntimeTarget::simulatorName,
              "The name of the simulator this `cudaq.Target` leverages. "
              "This will be empty for physical QPUs.")
      .def_ro("platform", &cudaq::RuntimeTarget::platformName,
              "The name of the quantum_platform implementation this "
              "`cudaq.Target` leverages.")
      .def_ro("description", &cudaq::RuntimeTarget::description,
              "A string describing the features for this `cudaq.Target`.")
      .def_ro("availability_diagnostic",
              &cudaq::RuntimeTarget::availabilityDiagnostic,
              "If this target is known but not available on the current host, "
              "a diagnostic explaining why; empty otherwise.")
      .def(
          "num_qpus",
          [](cudaq::RuntimeTarget &_) { return cudaq::platform_num_qpus(); },
          "Return the number of QPUs available in this `cudaq.Target`.")
      .def(
          "is_remote",
          [](cudaq::RuntimeTarget &_) { return cudaq::is_remote_platform(); },
          "Returns true if the target consists of a remote REST QPU.")
      .def(
          "is_emulated",
          [](cudaq::RuntimeTarget &_) { return cudaq::is_emulated_platform(); },
          "Returns true if the emulation mode for the target has been "
          "activated.")
      .def("get_precision", &cudaq::RuntimeTarget::get_precision,
           "Return the simulation precision for the current target.")
      .def(
          "__str__",
          [](cudaq::RuntimeTarget &self) {
            std::string targetInfo = fmt::format(
                "Target {}\n\tsimulator={}\n\tplatform={}"
                "\n\tdescription={}\n\tprecision={}\n",
                self.name, self.simulatorName, self.platformName,
                self.description,
                self.get_precision() == simulation_precision::fp32 ? "fp32"
                                                                   : "fp64");
            const std::string argHelperStr = self.get_target_args_help_string();
            if (!argHelperStr.empty()) {
              targetInfo += ("Supported Arguments:\n" + argHelperStr);
            }
            return targetInfo;
          },
          "Persist the information in this `cudaq.Target` to a string.");

  mod.def(
      "has_target",
      [&](const std::string &name, bool includeUnavailable) {
        return holder.hasTarget(name, includeUnavailable);
      },
      nanobind::arg("name"), nanobind::arg("include_unavailable") = false,
      "Return true if the `cudaq.Target` with the given name exists. By "
      "default only targets available on this host are considered.");
  mod.def(
      "reset_target",
      [&]() {
        holder.resetTarget();
        onTargetChange(holder.getTarget());
      },
      "Reset the current `cudaq.Target` to the default.");
  mod.def(
      "get_target",
      [&](const std::string &name) { return holder.getTarget(name); },
      "Return the `cudaq.Target` with the given name. Will raise an exception "
      "if the name is not valid.");
  mod.def(
      "get_target", [&]() { return holder.getTarget(); },
      "Return the `cudaq.Target` with the given name. Will raise an exception "
      "if the name is not valid.");
  mod.def(
      "get_compile_target",
      [](std::size_t qpuId) { return cudaq::get_compile_target(qpuId); },
      nanobind::arg("qpu_id") = 0,
      "Return the `CompileTarget` that kernels for QPU `qpu_id` of the "
      "current target are compiled against.");
  mod.def(
      "get_targets",
      [&](bool includeUnavailable) {
        return holder.getTargets(includeUnavailable);
      },
      nanobind::arg("include_unavailable") = false,
      "Return `cudaq.Target` instances. By default only targets available on "
      "this host are returned; pass `include_unavailable=True` to include "
      "known-but-unavailable targets (see `Target.availability_diagnostic`).");
  mod.def(
      "register_backend_path",
      [&](const std::string &pkgRoot) {
        holder.registerBackendPath(std::filesystem::path(pkgRoot));
      },
      "Register an external plugin package root with the CUDA-Q runtime. "
      "The directory must exist and contain a `targets/` subdirectory; every "
      "compiled target library (`.so`) or YAML file found there is made "
      "available as a target. Raises `RuntimeError` (with the offending path "
      "in the message) on validation failure.");
  mod.def(
      "_register_target_config",
      [&](const std::string &configPath) {
        return holder.registerTargetConfig(std::filesystem::path(configPath));
      },
      "Register the standalone target configuration YAML at @p configPath, "
      "named after the file stem. Throws a `RuntimeError` if the file does not "
      "exist. Returns false if a target of that name is already registered.\n\n"
      "This loads a standalone target configuration YAML file with no "
      "surrounding plugin layout. It is recommended to use "
      "`registerBackendPath` instead.");
  mod.def(
      "set_target",
      [&](const cudaq::RuntimeTarget &target,
          std::optional<cudaq::CompileTarget> compileTarget,
          nanobind::kwargs extraConfig) {
        auto config = parseTargetKwArgs(extraConfig);
        holder.setTarget(target.name, config, std::move(compileTarget));
        onTargetChange(target);
      },
      nanobind::arg("target"), nanobind::kw_only(),
      nanobind::arg("compile_target") = nanobind::none(),
      nanobind::arg("kwargs"),
      "Set the `cudaq.Target` that CUDA-Q kernels run on. Kernels are "
      "compiled against `compile_target` if given, and against the target's "
      "default compile target otherwise. Can provide optional, "
      "target-specific configuration data via Python kwargs.");
  mod.def(
      "set_target",
      [&](const std::string &name,
          std::optional<cudaq::CompileTarget> compileTarget,
          nanobind::kwargs extraConfig) {
        auto config = parseTargetKwArgs(extraConfig);
        holder.setTarget(name, config, std::move(compileTarget));
        onTargetChange(holder.getTarget());
      },
      nanobind::arg("target"), nanobind::kw_only(),
      nanobind::arg("compile_target") = nanobind::none(),
      nanobind::arg("kwargs"),
      "Set the `cudaq.Target` with given name that CUDA-Q kernels run on. "
      "Kernels are compiled against `compile_target` if given, and against "
      "the target's default compile target otherwise. Can provide optional, "
      "target-specific configuration data via Python kwargs.");
  mod.def(
      "set_target",
      [&](const cudaq::CompileTarget &compileTarget,
          nanobind::object runtimeEndpoint) {
        holder.setTarget(compileTarget,
                         makeRuntimeEndpoint(std::move(runtimeEndpoint)));
        onTargetChange(holder.getTarget());
      },
      "Set the `cudaq._experimental.CustomTarget` to be used for CUDA-Q kernel "
      "execution. ");
  mod.def(
      "register_set_target_callback",
      [&](std::function<void(const cudaq::RuntimeTarget &)> callback,
          const std::string &id) {
        // If we're in an environment that disallows target changes, do nothing.
        // For example, this can happen when running C++ with an embedded Python
        // plugin.
        if (!cudaq::detail::canModifyTarget())
          return;
        registerSetTargetCallback(callback, id);
        // Execute the callback on the current target
        callback(holder.getTarget());
      },
      "Register a callback function to be executed when the runtime target is "
      "changed. The string `id` can be used to identify the callback for "
      "replacement/removal purposes.");
  mod.def(
      "unregister_set_target_callback",
      [](const std::string &id) {
        // If we're in an environment that disallows target changes, do nothing.
        if (!cudaq::detail::canModifyTarget())
          return;
        unregisterSetTargetCallback(id);
      },
      "Unregister a callback identified by the input identifier.");

  nanobind::module_::import_("atexit").attr("register")(
      nanobind::cpp_function([]() {
        // Perform cleanup of registered callbacks, which might be Python
        // objects.
        g_callbacks.clear();
      }));

  // An async task holds a clone of its kernel's MLIR module and may call back
  // into Python, but the queues are only joined at static destruction, after
  // the interpreter and the global MLIR context are gone.
  nanobind::module_::import_("atexit").attr("register")(
      nanobind::cpp_function([]() {
        // Drop the GIL: a task finishing up may need it.
        nanobind::gil_scoped_release release;
        detail::shutdownExecutionQueues();
      }));
}
