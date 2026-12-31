/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PyRuntimeEndpoint.h"
#include "common/FmtCore.h"
#include "common/KernelArgs.h"
#include "common/NoiseModel.h"
#include "cudaq_internal/compiler/CompiledModuleHelper.h"
#include "py_alt_launch_kernel.h"
#include "utils/OpaqueArguments.h"
#include "cudaq/algorithms/dem/policy.h"
#include "cudaq/algorithms/estimate/policy.h"
#include "cudaq/algorithms/observe/policy.h"
#include "cudaq/algorithms/policies.h"
#include "cudaq/algorithms/run/policy.h"
#include "cudaq/algorithms/sample/policy.h"
#include "cudaq/platform.h"
#include "cudaq/runtime/logger/logger.h"
#include "cudaq/utils/cudaq_utils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/string.h>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

using namespace cudaq;

/// Get the class nameof the Python object 'obj'
static std::string getPythonClassName(const nanobind::object &obj) {
  try {
    auto classObj = obj.attr("__class__");
    if (nanobind::hasattr(classObj, "__name__"))
      return nanobind::cast<std::string>(classObj.attr("__name__"));
  } catch (...) {
  }
  return "";
}

/// Get the name of the Python type bound to the C++ type `T`.
template <typename T>
static std::string getBoundTypeName() {
  auto resultType = nanobind::type_name(nanobind::type<T>());
  auto str = nanobind::cast<std::string>(resultType);
  return str.substr(str.find_last_of(".") + 1);
}

/// Wrap our Python object in a shared pointer so that it can be copied around
/// without GIL.
using PyObj = std::shared_ptr<nanobind::object>;
static PyObj makeEndpointHandle(nanobind::object obj) {

  // Our object handle can outlive the interpreter, in which case there is no
  // refcount left to decrement.
  auto objDestructor = +[](nanobind::object *obj) {
    if (!obj || !obj->is_valid()) {
      delete obj;
      return;
    }

    if (!Py_IsInitialized()) {
      (void)obj->release();
      delete obj;
      return;
    }

    nanobind::gil_scoped_acquire gil;
    delete obj;
  };
  return std::shared_ptr<nanobind::object>(new nanobind::object(std::move(obj)),
                                           objDestructor);
}

namespace {

/// Find the kernel in the compiled module's MLIR, if available. A target
/// pipeline may have lowered the kernel from `func.func` to `llvm.func`.
mlir::FunctionOpInterface lookupKernel(const CompiledModule &compiled) {
  auto artifact = compiled.getMlir();
  if (!artifact) {
    return {};
  }
  auto module = cudaq_internal::compiler::CompiledModuleHelper::getMlirModuleOp(
      *artifact);
  if (!module) {
    return {};
  }
  return module.lookupSymbol<mlir::FunctionOpInterface>(
      runtime::cudaqGenPrefixName + compiled.getName());
}

/// The `cudaq::KernelArgs` view handed to a Python endpoint.
///
/// Unlike `KernelArgs`, this does not support packed arguments (a C++-only
/// path). It carries the argument types recovered from the compiled module so
/// that scalar arguments can be converted back to Python values.
struct PyKernelArgs {
  std::span<void *const> args;
  std::optional<std::vector<mlir::Type>> argTypes;
  mlir::ModuleOp module;

  PyKernelArgs() = default;

  PyKernelArgs(KernelArgs kargs, const CompiledModule &compiled) {
    if (kargs.hasPacked() && !kargs.hasTypeErased())
      CUDAQ_WARN("Packed arguments are not supported for Python runtime "
                 "endpoints. Ignoring arguments.");
    if (auto typeErasedArgs = kargs.getTypeErased())
      args = typeErasedArgs.value();
    parseSignature(compiled);
  }

  /// Convert a single kernel argument to a Python object.
  static nanobind::object convertArg(mlir::ModuleOp module, mlir::Type ty,
                                     void *data) {
    if (!data)
      return nanobind::none();
    if (!mlir::isa<mlir::IntegerType, mlir::FloatType, mlir::ComplexType>(ty))
      throw std::runtime_error("unsupported argument type: " +
                               mlirTypeToString(ty));
    return convertResult(module, ty, reinterpret_cast<char *>(data));
  }

  std::string repr() const {
    if (!argTypes)
      return "KernelArgs(<unknown args>)";

    std::string out = "KernelArgs([";
    for (std::size_t i = 0; i < argTypes->size(); ++i) {
      if (i)
        out += ", ";
      mlir::Type ty = (*argTypes)[i];
      void *data = i < args.size() ? args[i] : nullptr;
      try {
        nanobind::object obj = convertArg(module, ty, data);
        out += nanobind::cast<std::string>(
            nanobind::steal<nanobind::object>(PyObject_Repr(obj.ptr())));
      } catch (const std::exception &) {
        out += "<instance of " + mlirTypeToString(ty) + ">";
      }
    }
    out += "])";
    return out;
  }

private:
  /// Recover the kernel argument types from the compiled module's MLIR.
  void parseSignature(const CompiledModule &compiled) {
    auto function = lookupKernel(compiled);
    if (!function)
      return;
    auto inputs = function.getArgumentTypes();
    module = function->getParentOfType<mlir::ModuleOp>();
    argTypes = std::vector<mlir::Type>(inputs.begin(), inputs.end());
  }
};

/// Map launch policies onto Python endpoint protocols.
template <launch_policy Policy>
struct PyProtocol {};

/// Result handling for protocols whose endpoint method returns the Python
/// binding of the policy's result type.
template <launch_policy Policy>
struct PyBoundResultProtocol {
  static std::monostate resultSchema(const Policy &, const CompiledModule &) {
    return {};
  }

  static typename Policy::result_type
  convertResult(const Policy &, std::monostate,
                const nanobind::object &result) {
    using Result = typename Policy::result_type;
    if (!nanobind::isinstance<Result>(result)) {
      auto got = getPythonClassName(result);
      auto expected = getBoundTypeName<Result>();
      std::stringstream errMsg;
      errMsg << "Expected runtime endpoint method '"
             << PyProtocol<Policy>::Method << "' to return a " << expected;
      if (!got.empty())
        errMsg << ", but got '" << got << "'";
      errMsg << ".";
      throw nanobind::type_error(errMsg.str().c_str());
    }
    return nanobind::cast<Result>(result);
  }
};

template <>
struct PyProtocol<sample_policy> : PyBoundResultProtocol<sample_policy> {
  static constexpr const char *Method = "sample";

  static nanobind::dict kwargs(const sample_policy &policy) {
    nanobind::dict kw;
    kw["shots_count"] = policy.options.shots;
    kw["explicit_measurements"] = policy.options.explicit_measurements;
    return kw;
  }
};

template <>
struct PyProtocol<run_policy> {
  static constexpr const char *Method = "run";

  static nanobind::dict kwargs(const run_policy &policy) {
    nanobind::dict kw;
    kw["shots_count"] = policy.shots;
    kw["noise_model"] =
        nanobind::cast(policy.noiseModel, nanobind::rv_policy::copy);
    return kw;
  }

  /// Read the return type that the frontend recorded before lowering the
  /// kernel.
  static mlir::Type readReturnType(const CompiledModule &module,
                                   const std::string &name) {
    auto function = lookupKernel(module);
    // GenKernelExecution annotates the generated .run wrapper. A native C++
    // caller dispatches its original entry and does not expose this schema.
    if (function && function.getName().ends_with(".run")) {
      auto types =
          function->getAttrOfType<mlir::ArrayAttr>(runtime::enableCudaqRun);
      if (types && types.size() == 1) {
        if (auto attr = mlir::dyn_cast<mlir::TypeAttr>(types[0])) {
          return attr.getValue();
        }
      }
    }
    throw std::runtime_error(
        fmt::format("Python run endpoints require a compiled .run entry with "
                    "return type metadata for kernel '{}'",
                    name));
  }

  /// Select the Boolean result shape that the Python endpoint can return.
  static bool resultSchema(const run_policy &policy,
                           const CompiledModule &module) {
    // The Python frontend appends a process-specific address and run suffix.
    auto name = policy.kernelName.substr(0, policy.kernelName.find(".."));
    if (name.ends_with(".run")) {
      name.resize(name.size() - std::string_view(".run").size());
    }
    auto returnType = readReturnType(module, name);
    if (returnType.isInteger(1)) {
      return false;
    }
    if (auto sequence = mlir::dyn_cast<cc::SequenceType>(returnType)) {
      if (sequence.getElementType().isInteger(1)) {
        return true;
      }
    }
    throw nanobind::type_error(
        fmt::format("Python run endpoints require a kernel returning bool or "
                    "list[bool], but kernel '{}' has return type '{}'",
                    name, mlirTypeToString(returnType))
            .c_str());
  }

  /// Encode a Python bool. Diagnostics use tp_name to identify extension types.
  static const char *checkedBit(nanobind::handle value, std::size_t shot,
                                std::optional<std::size_t> element = {}) {
    if (!PyBool_Check(value.ptr())) {
      throw nanobind::type_error(
          fmt::format("Expected a bool for shot {}{}, got '{}'", shot,
                      element ? fmt::format(", element {}", *element) : "",
                      Py_TYPE(value.ptr())->tp_name)
              .c_str());
    }
    return value.ptr() == Py_True ? "true" : "false";
  }

  /// Encode the endpoint's shot values in CUDA-Q's output-record format.
  static run_result convertResult(const run_policy &policy, bool listResult,
                                  const nanobind::object &result) {
    const auto shots = policy.shots;
    if (!PyList_CheckExact(result.ptr())) {
      throw nanobind::type_error(
          fmt::format("Expected the run endpoint to return a built-in list of "
                      "shots, got '{}'",
                      Py_TYPE(result.ptr())->tp_name)
              .c_str());
    }
    const auto batch = nanobind::borrow<nanobind::list>(result);
    if (batch.size() != shots) {
      throw nanobind::value_error(
          fmt::format(
              "Run endpoint batch length {} does not match shot count {}",
              batch.size(), shots)
              .c_str());
    }

    // Match __quantum__rt__bool_record_output and
    // __quantum__rt__bool_span_record_output in NVQIR.cpp. RecordLogParser
    // reads these labels and element indexes.
    std::string log;
    for (std::size_t i = 0; i < shots; ++i) {
      auto shot = batch[i];
      if (!listResult) {
        log += fmt::format("OUTPUT\tBOOL\t{}\ti1\n", checkedBit(shot, i));
        continue;
      }
      if (!PyList_CheckExact(shot.ptr())) {
        throw nanobind::type_error(
            fmt::format(
                "Expected a built-in list of bools for shot {}, got '{}'", i,
                Py_TYPE(shot.ptr())->tp_name)
                .c_str());
      }
      auto values = nanobind::borrow<nanobind::list>(shot);
      log += fmt::format("OUTPUT\tARRAY\t{}\tarray<i1 x {}>\n", values.size(),
                         values.size());
      for (std::size_t j = 0; j < values.size(); ++j) {
        log += fmt::format("OUTPUT\tBOOL\t{}\t[{}]\n",
                           checkedBit(values[j], i, j), j);
      }
    }
    return {std::move(log)};
  }
};

template <>
struct PyProtocol<observe_policy> : PyBoundResultProtocol<observe_policy> {
  static constexpr const char *Method = "observe";

  static nanobind::dict kwargs(const observe_policy &policy) {
    nanobind::dict kw;
    if (policy.options.shots >= 0)
      kw["shots_count"] = policy.options.shots;
    kw["spin_operator"] =
        nanobind::cast(policy.spin, nanobind::rv_policy::copy);
    return kw;
  }
};

template <>
struct PyProtocol<dem_policy> : PyBoundResultProtocol<dem_policy> {
  static constexpr const char *Method = "dem_from_kernel";

  static nanobind::dict kwargs(const dem_policy &policy) {
    const auto &opts = policy.options;
    nanobind::dict kw;
    if (policy.noiseModel)
      kw["noise_model"] = policy.noiseModel;
    else
      kw["noise_model"] = nanobind::none();
    kw["decompose_errors"] = opts.decompose_errors;
    kw["fold_loops"] = opts.fold_loops;
    kw["allow_gauge_detectors"] = opts.allow_gauge_detectors;
    kw["approximate_disjoint_errors_threshold"] =
        opts.approximate_disjoint_errors_threshold;
    kw["ignore_decomposition_failures"] = opts.ignore_decomposition_failures;
    kw["block_decomposition_from_introducing_remnant_edges"] =
        opts.block_decomposition_from_introducing_remnant_edges;
    kw["return_measurement_matrices"] = opts.return_measurement_matrices;
    return kw;
  }
};

template <>
struct PyProtocol<estimate_policy> : PyBoundResultProtocol<estimate_policy> {
  static constexpr const char *Method = "estimate";

  static nanobind::dict kwargs(const estimate_policy &policy) {
    nanobind::dict kw;
    if (policy.choice)
      kw["choice"] = nanobind::cast(policy.choice);
    else
      kw["choice"] = nanobind::none();
    return kw;
  }
};

/// Subset of launch policies that are supported in Python.
template <typename Policy>
concept PyLaunchPolicy = requires { PyProtocol<Policy>::Method; };

} // namespace

/// Dispatch a launch of \p policy to the Python object held in \p impl.
template <PyLaunchPolicy Policy>
static typename Policy::result_type
pyLaunch(std::any &impl, const Policy &policy, const CompiledModule &module,
         KernelArgs args) {
  using Protocol = PyProtocol<Policy>;

  nanobind::gil_scoped_acquire gil;

  auto &obj = *std::any_cast<PyObj &>(impl);
  if (!nanobind::hasattr(obj, Protocol::Method)) {
    // We expect the method to be available but it isn't - the user probably
    // mutated the endpoint after setting it.
    auto objClassName = getPythonClassName(obj);
    throw std::runtime_error(
        std::string("Expected runtime endpoint") +
        (objClassName.empty() ? "" : " of type '" + objClassName + "'") +
        " to implement '" + Protocol::Method +
        "'. Was the runtime endpoint mutated? To fix this error, call "
        "`cudaq.set_target` with the new object.");
  }

  CUDAQ_INFO("Dispatching a '{}' launch to the Python runtime endpoint.",
             get_policy_name(policy));

  // Hand ownership of (a copy of) the module to Python
  auto pyModule =
      nanobind::cast(CompiledModule(module), nanobind::rv_policy::move);
  auto pyArgs = nanobind::cast(PyKernelArgs(std::move(args), module),
                               nanobind::rv_policy::move);

  auto kwargs = Protocol::kwargs(policy);
  const auto schema = Protocol::resultSchema(policy, module);
  auto result = detail::try_finally(
      [&] { return obj.attr(Protocol::Method)(pyModule, pyArgs, **kwargs); },
      [&] {
        // The endpoint may retain this view after the launch releases its
        // arguments.
        *nanobind::inst_ptr<PyKernelArgs>(pyArgs) = {};
      });
  return Protocol::convertResult(policy, schema, result);
}

static bool getAttrOrDefault(const nanobind::object &obj, const char *attr,
                             bool defaultValue) {
  if (nanobind::hasattr(obj, attr))
    return nanobind::cast<bool>(obj.attr(attr));
  return defaultValue;
}

/// Read an optional boolean attribute. A missing attribute and `None` both mean
/// "not specified".
static std::optional<bool> getOptionalAttr(const nanobind::object &obj,
                                           const char *attr) {
  if (!nanobind::hasattr(obj, attr))
    return std::nullopt;
  auto value = obj.attr(attr);
  if (value.is_none())
    return std::nullopt;
  return nanobind::cast<bool>(value);
}

RuntimeEndpoint cudaq::makeRuntimeEndpoint(nanobind::object obj) {
  nanobind::gil_scoped_acquire gil;
  bool allNullptr = true;
  RuntimeEndpoint endpoint;
  endpoint.dispatch = detail::DispatchTable<all_policies>::create(
      // Note: this fixes the set of supported policies at construction time.
      // This means we currently don't support changing the set of supported
      // policies after `cudaq.set_target` is called.
      [&obj, &allNullptr]<typename Policy>() -> detail::launch_fn_type<Policy> {
        if constexpr (PyLaunchPolicy<Policy>) {
          if (!nanobind::hasattr(obj, PyProtocol<Policy>::Method))
            return nullptr;
          allNullptr = false;
          return &pyLaunch<Policy>;
        } else {
          return nullptr;
        }
      });

  if (allNullptr) {
    std::stringstream errMsg;
    auto className = getPythonClassName(obj);
    errMsg << (className.empty() ? "Object passed to `cudaq.set_target`"
                                 : "Object of type '" + className + "'");
    errMsg << " is not a valid runtime endpoint: it must define at least one "
              "launch policy";
    throw nanobind::type_error(errMsg.str().c_str());
  }

  endpoint.isSimulator = getAttrOrDefault(obj, "is_simulator", true);
  endpoint.isRemote = getAttrOrDefault(obj, "is_remote", false);
  endpoint.isEmulated = getAttrOrDefault(obj, "is_emulated", false);
  endpoint.supportsJit = getAttrOrDefault(obj, "supports_jit", true);
  endpoint.supportsBatchedRun = getOptionalAttr(obj, "supports_batched_run");
  endpoint.impl = makeEndpointHandle(std::move(obj));
  return endpoint;
}

void cudaq::bindRuntimeEndpoint(nanobind::module_ &mod) {
  nanobind::class_<PyKernelArgs>(mod, "KernelArgs",
                                 "The processed arguments of a kernel launch.")
      .def(
          "__len__",
          [](const PyKernelArgs &self) -> std::size_t {
            if (!self.argTypes)
              throw std::runtime_error("unknown number of arguments");
            return self.argTypes->size();
          },
          "The number of kernel arguments.")
      .def(
          "__getitem__",
          [](const PyKernelArgs &self, std::size_t i) -> nanobind::object {
            if (!self.argTypes)
              throw std::runtime_error("unknown argument type");
            if (i >= self.argTypes->size() || i >= self.args.size())
              throw nanobind::index_error();
            return PyKernelArgs::convertArg(self.module, (*self.argTypes)[i],
                                            self.args[i]);
          },
          "Convert the argument at the given index to a Python value. "
          "Currently only supports a limited set of types.")
      .def("__repr__", &PyKernelArgs::repr);
}
