/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CircuitSimulator.h"
#include "NVQIRUtil.h"
#include "QIRTypes.h"
#include "common/AnalysisScope.h"
#include "common/PluginUtils.h"
#include "common/Trace.h"
#include "resourcecounter/ResourceCounterScope.h"
#include "cudaq/qis/qudit.h"
#include "cudaq/qis/state.h"
#include "cudaq/runtime/logger/logger.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdarg>
#include <cstdint>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

/// This file implements the primary QIR quantum-classical runtime API used
/// by the CUDA-Q compilation platform.

// Useful preprocessor defines for building up the
// NVQIR quantum instruction functions
#define CONCAT(a, b) CONCAT_INNER(a, b)
#define CONCAT_INNER(a, b) a##b
#define QIS_FUNCTION_NAME(GATENAME) CONCAT(__quantum__qis__, GATENAME)
#define QIS_FUNCTION_CTRL_NAME(GATENAME)                                       \
  CONCAT(CONCAT(__quantum__qis__, GATENAME), __ctl)
// Note: Explicit control values use NVQIR extension symbols so the existing
// `__quantum__qis__` function signatures stay unchanged.
#define QIS_FUNCTION_CTRL_VALUES_NAME(GATENAME)                                \
  CONCAT(CONCAT(__nvqir__qis__, GATENAME), __ctl_values)
#define QIS_FUNCTION_BODY_NAME(GATENAME)                                       \
  CONCAT(CONCAT(__quantum__qis__, GATENAME), __body)

// Is the library initialized?
thread_local bool initialized = false;
thread_local nvqir::CircuitSimulator *simulator;
inline static constexpr std::string_view GetCircuitSimulatorSymbol =
    "getCircuitSimulator";

// The following maps are used to map Qubits to Results, and Results to boolean
// values. The pointer values may be integers if they are referring to Base
// Profile or Adaptive Profile QIR programs, so it is generally not safe to
// dereference them.
static thread_local std::map<Qubit *, Result *> measQB2Res;
static thread_local std::map<Result *, Qubit *> measRes2QB;
static thread_local std::map<Result *, Result> measRes2Val;
static thread_local std::vector<std::int64_t> measHandle2Index;

/// @brief Hands each thread its own simulator by cloning an externally
/// provided prototype (for example from Python). The prototype is thread_local
/// to the thread that set it. If that thread exits, a new one is built from
/// `factory`.
class ExternallyProvidedSimGenerator {
public:
  using Factory = nvqir::CircuitSimulator *(*)();

  ExternallyProvidedSimGenerator(nvqir::CircuitSimulator *sim, Factory factory)
      : prototype(sim), factory(factory) {
    std::lock_guard<std::mutex> lock(mutex());
    adoptOnCurrentThread();
  }
  ~ExternallyProvidedSimGenerator() {
    std::lock_guard<std::mutex> lock(mutex());
    if (owner)
      owner->generator = nullptr;
  }

  nvqir::CircuitSimulator *operator()() {
    std::lock_guard<std::mutex> lock(mutex());
    if (prototype)
      return prototype->clone();
    if (!factory)
      throw std::runtime_error(
          "The circuit simulator was configured on a thread that has since "
          "exited. Set the target again to configure a new simulator.");
    // The owning thread exited so adopt this thread's instance.
    prototype = factory();
    adoptOnCurrentThread();
    return prototype;
  }

private:
  /// Clears the prototype when its owning thread exits.
  struct OwnerGuard {
    ExternallyProvidedSimGenerator *generator = nullptr;
    ~OwnerGuard() {
      std::lock_guard<std::mutex> lock(mutex());
      if (generator && generator->owner == this) {
        generator->owner = nullptr;
        generator->prototype = nullptr;
      }
    }
  };

  static std::mutex &mutex() {
    // Leaked so it outlives static destruction.
    static auto *m = new std::mutex;
    return *m;
  }

  // Requires `mutex()` to be held.
  void adoptOnCurrentThread() {
    thread_local OwnerGuard guard;
    if (owner)
      owner->generator = nullptr;
    owner = &guard;
    owner->generator = this;
  }

  nvqir::CircuitSimulator *prototype;
  Factory factory;
  OwnerGuard *owner = nullptr;
};
static std::unique_ptr<ExternallyProvidedSimGenerator> externSimGenerator;

// Callback for lazy simulator initialization. When set, NVQIR calls this
// before falling back to dlsym when no simulator has been configured yet.
// Used by the Python LinkedLibraryHolder to defer target initialization
// until the simulator is actually needed.
static void (*simulatorInitCallback)() = nullptr;

extern "C" {
static void
setExternalCircuitSimulator(nvqir::CircuitSimulator *sim,
                            ExternallyProvidedSimGenerator::Factory factory) {
  simulator = sim;
  externSimGenerator.reset();
  externSimGenerator =
      std::make_unique<ExternallyProvidedSimGenerator>(sim, factory);
  CUDAQ_INFO("[runtime] Setting the circuit simulator to {}.", sim->name());
}

void __nvqir__setCircuitSimulator(nvqir::CircuitSimulator *sim) {
  setExternalCircuitSimulator(sim, nullptr);
}

/// Like `__nvqir__setCircuitSimulator`, but can recover if the calling thread
/// exits.
void __nvqir__setCircuitSimulatorFactory(
    nvqir::CircuitSimulator *(*factory)()) {
  setExternalCircuitSimulator(factory(), factory);
}

void __nvqir__setSimulatorInitCallback(void (*callback)()) {
  simulatorInitCallback = callback;
}
}

namespace nvqir {

/// @brief Return the single simulation backend pointer, create if not created
/// already.
/// @return
CircuitSimulator *getCircuitSimulatorInternal() {
  if (auto *analysisSim = cudaq::detail::AnalysisScope::active_simulator())
    return analysisSim;

  if (simulator)
    return simulator;

  if (externSimGenerator) {
    simulator = (*externSimGenerator)();
    return simulator;
  }

  // Lazy init: let the caller (e.g., Python LinkedLibraryHolder) load
  // and configure the default simulator on demand.
  if (simulatorInitCallback) {
    auto callback = simulatorInitCallback;
    simulatorInitCallback = nullptr;
    callback();
    if (simulator)
      return simulator;
    if (externSimGenerator) {
      simulator = (*externSimGenerator)();
      return simulator;
    }
  }

  simulator = cudaq::getUniquePluginInstance<CircuitSimulator>(
      GetCircuitSimulatorSymbol);
  CUDAQ_INFO("Creating the {} backend.", simulator->name());
  return simulator;
}

void setRandomSeed(std::size_t seed) {
  getCircuitSimulatorInternal()->setRandomSeed(seed);
}

/// @brief The QIR spec allows for dynamic qubit management, where the qubit
/// pointers are true pointers, but the Base Profile and Adaptive profiles
/// require that qubits are identified by an integer value that is bitcast to a
/// pointer.
thread_local static bool qubitPtrIsIndex = false;
void toggleDynamicQubitManagement() { qubitPtrIsIndex = !qubitPtrIsIndex; }

/// @brief Tell the simulator we are about to finalize MPI.
void tearDownBeforeMPIFinalize() {
  getCircuitSimulatorInternal()->tearDownBeforeMPIFinalize();
}

/// @brief Store allocated Qubit pointers
thread_local static std::vector<std::unique_ptr<Qubit>> allocatedSingleQubits;

/// @brief Utility function mapping qubit ids to a QIR Array pointer
// Qubits are newly constructed in the returned array. Hence, the caller must
// manage their lifetime.
// For example, this can be used for allocating qubit arrays whereby the
// corresponding deallocation (`__quantum__rt__qubit_release_array`) would clean
// up the qubits.
//
// IMPORTANT: don't use this for borrowed qubit indices as that
// will result in leak.
Array *vectorSizetToArray(std::vector<std::size_t> &idxs) {
  Array *newArray = new Array(idxs.size(), sizeof(std::size_t));
  for (std::size_t i = 0; i < idxs.size(); i++) {
    auto qbit = new Qubit{idxs[i]};
    auto arrayPtr = (*newArray)[i];
    *reinterpret_cast<Qubit **>(arrayPtr) = qbit;
  }
  nvqir::ArrayTracker::getInstance().track(newArray);
  return newArray;
}

/// @brief Utility function mapping a QIR Array pointer to a vector of ids
std::vector<std::size_t> arrayToVectorSizeT(Array *arr) {
  assert(arr && "array must not be null");
  std::vector<std::size_t> ret;
  const auto arrSize = arr->size();
  for (std::size_t i = 0; i < arrSize; ++i) {
    auto arrayPtr = (*arr)[i];
    Qubit *idxVal = *reinterpret_cast<Qubit **>(arrayPtr);
    if (qubitPtrIsIndex)
      ret.push_back(reinterpret_cast<intptr_t>(idxVal));
    else
      ret.push_back(idxVal->idx);
  }
  return ret;
}

/// @brief Utility function mapping a QIR Qubit pointer to its id
std::size_t qubitToSizeT(Qubit *q) {
  if (qubitPtrIsIndex)
    return (intptr_t)q;
  assert(q && "qubit must not be null");
  return q->idx;
}

template <typename T>
concept FloatType = std::is_same<T, float>::value;

template <typename T>
concept DoubleType = std::is_same<T, double>::value;

template <typename T>
concept SimPrecisionType = FloatType<T> || DoubleType<T>;

template <FloatType T>
constexpr std::string_view typeName() {
  return "float";
}

template <DoubleType T>
constexpr std::string_view typeName() {
  return "double";
}

/// Input was complex<float>/complex<double> but we prefer
/// complex<double>/complex<float>. Make a copy, extending or truncating the
/// values.
template <SimPrecisionType To, SimPrecisionType From>
std::unique_ptr<std::complex<To>[]> convertToComplex(std::complex<From> *data,
                                                     std::size_t numQubits) {
  // The state size is `2^numQubits`
  auto size = pow(2, numQubits);
  constexpr auto toType = typeName<To>();
  constexpr auto fromType = typeName<From>();
  CUDAQ_INFO("copying {} complex<{}> values to complex<{}>", size, fromType,
             toType);

  auto convertData = std::make_unique<std::complex<To>[]>(size);
  for (std::size_t i = 0; i < size; ++i)
    convertData[i] = std::complex<To>{static_cast<To>(data[i].real()),
                                      static_cast<To>(data[i].imag())};
  return convertData;
}

/// Input was float/double but we prefer complex<float>/complex<double>.
/// Make a copy, extending or truncating the values.
template <SimPrecisionType To, SimPrecisionType From>
std::unique_ptr<std::complex<To>[]> convertToComplex(From *data,
                                                     std::size_t numQubits) {
  // The state size is `2^numQubits`
  auto size = pow(2, numQubits);
  constexpr auto toType = typeName<To>();
  constexpr auto fromType = typeName<From>();
  CUDAQ_INFO("copying {} {} values to complex<{}>", size, fromType, toType);

  auto convertData = std::make_unique<std::complex<To>[]>(size);
  for (std::size_t i = 0; i < size; ++i)
    convertData[i] =
        std::complex<To>{static_cast<To>(data[i]), static_cast<To>(0.0)};
  return convertData;
}
} // namespace nvqir

using namespace nvqir;

template <typename VAL>
void quantumRTGenericRecordOutput(const char *type, VAL val,
                                  const char *label) {
  // A launch that does not collect the output has a channel of its own.
  if (auto *context = cudaq::getExecutionContext();
      context && context->output) {
    std::ostringstream value;
    value << val;
    context->output->record(type, value.str(), label);
    return;
  }
  auto *circuitSimulator = nvqir::getCircuitSimulatorInternal();
  std::ostringstream ss;
  ss << "OUTPUT\t" << type << "\t" << val << '\t';
  if (label)
    ss << label;
  ss << '\n';
  circuitSimulator->outputLog += ss.str();
}

extern "C" {

void print_i64(const char *msg, std::size_t i) { printf(msg, i); }
void print_f64(const char *msg, double f) { printf(msg, f); }

/// @brief Return whether or not the NVQIR runtime is running with dynamic qubit
/// management (qubits are pointers) or not (qubits are integers).
bool __quantum__rt__is_dynamic_qubit_management() { return !qubitPtrIsIndex; }

/// @brief Set whether or not the NVQIR runtime is running with dynamic qubit
/// management (qubits are pointers) or not (qubits are integers).
void __quantum__rt__set_dynamic_qubit_management(bool isDynamic) {
  qubitPtrIsIndex = !isDynamic;
}

/// @brief QIR Initialization function
void __quantum__rt__initialize(int argc, std::int8_t **argv) {
  if (!initialized) {
    // We may need this init function later....
    initialized = true;
  }
}

/// @brief Finalize the NVQIR library
void __quantum__rt__finalize() {
  // retaining this, may want it later
}

/// @brief QIR function for allocated a qubit array
Array *__quantum__rt__qubit_allocate_array(std::uint64_t numQubits) {
  ScopedTraceWithContext("NVQIR::qubit_allocate_array", numQubits);
  __quantum__rt__initialize(0, nullptr);
  auto qubitIdxs =
      nvqir::getCircuitSimulatorInternal()->allocateQubits(numQubits);
  return vectorSizetToArray(qubitIdxs);
}

Array *__quantum__rt__qubit_allocate_array_with_state_complex32(
    std::uint64_t numQubits, std::complex<float> *data);

Array *__quantum__rt__qubit_allocate_array_with_state_complex64(
    std::uint64_t numQubits, std::complex<double> *data) {
  ScopedTraceWithContext("NVQIR::qubit_allocate_array_with_data_complex64",
                         numQubits);
  __quantum__rt__initialize(0, nullptr);
  if (numQubits > 10)
    throw std::runtime_error(
        "State vector initialization with more than 10 qubits is not "
        "supported. Requested " +
        std::to_string(numQubits) + " qubits.");
  if (nvqir::getCircuitSimulatorInternal()->isDoublePrecision()) {
    auto qubitIdxs = nvqir::getCircuitSimulatorInternal()->allocateQubits(
        numQubits, data, cudaq::simulation_precision::fp64);
    return vectorSizetToArray(qubitIdxs);
  }
  auto convertData = convertToComplex<float>(data, numQubits);
  auto qubitIdxs = nvqir::getCircuitSimulatorInternal()->allocateQubits(
      numQubits, convertData.get(), cudaq::simulation_precision::fp32);
  return vectorSizetToArray(qubitIdxs);
}

Array *
__quantum__rt__qubit_allocate_array_with_state_fp64(std::uint64_t numQubits,
                                                    double *data) {
  ScopedTraceWithContext("NVQIR::qubit_allocate_array_with_data_fp64",
                         numQubits);
  if (nvqir::getCircuitSimulatorInternal()->isDoublePrecision()) {
    auto convertData = convertToComplex<double>(data, numQubits);
    return __quantum__rt__qubit_allocate_array_with_state_complex64(
        numQubits, convertData.get());
  }
  auto convertData = convertToComplex<float>(data, numQubits);
  return __quantum__rt__qubit_allocate_array_with_state_complex32(
      numQubits, convertData.get());
}

Array *__quantum__rt__qubit_allocate_array_with_state_ptr(
    cudaq::SimulationState *state) {
  if (!state)
    throw std::invalid_argument("[NVQIR] Invalid simulation state encountered "
                                "in qubit array allocation.");
  ScopedTraceWithContext(
      "NVQIR::__quantum__rt__qubit_allocate_array_with_state_ptr",
      state->getNumQubits());

  __quantum__rt__initialize(0, nullptr);
  auto qubitIdxs = nvqir::getCircuitSimulatorInternal()->allocateQubits(
      state->getNumQubits(), state);
  return vectorSizetToArray(qubitIdxs);
}

Array *
__quantum__rt__qubit_allocate_array_with_cudaq_state_ptr(std::uint64_t,
                                                         cudaq::state *state) {
  if (!state)
    throw std::invalid_argument("[NVQIR] Invalid state encountered "
                                "in qubit array allocation.");
  ScopedTraceWithContext(
      "NVQIR::__quantum__rt__qubit_allocate_array_with_cudaq_state_ptr",
      state->get_num_qubits());

  auto simStatePtr = cudaq::state_helper::getSimulationState(state);
  return __quantum__rt__qubit_allocate_array_with_state_ptr(simStatePtr);
}

Array *__quantum__rt__qubit_allocate_array_with_state_complex32(
    std::uint64_t numQubits, std::complex<float> *data) {
  ScopedTraceWithContext("NVQIR::qubit_allocate_array_with_data_complex32",
                         numQubits);
  __quantum__rt__initialize(0, nullptr);
  if (numQubits > 10)
    throw std::runtime_error(
        "State vector initialization with more than 10 qubits is not "
        "supported. Requested " +
        std::to_string(numQubits) + " qubits.");
  if (nvqir::getCircuitSimulatorInternal()->isSinglePrecision()) {
    auto qubitIdxs = nvqir::getCircuitSimulatorInternal()->allocateQubits(
        numQubits, data, cudaq::simulation_precision::fp32);
    return vectorSizetToArray(qubitIdxs);
  }
  auto convertData = convertToComplex<double>(data, numQubits);
  auto qubitIdxs = nvqir::getCircuitSimulatorInternal()->allocateQubits(
      numQubits, convertData.get(), cudaq::simulation_precision::fp64);
  return vectorSizetToArray(qubitIdxs);
}

Array *
__quantum__rt__qubit_allocate_array_with_state_fp32(std::uint64_t numQubits,
                                                    float *data) {
  ScopedTraceWithContext("NVQIR::qubit_allocate_array_with_data_fp32",
                         numQubits);
  if (nvqir::getCircuitSimulatorInternal()->isSinglePrecision()) {
    auto convertData = convertToComplex<float>(data, numQubits);
    return __quantum__rt__qubit_allocate_array_with_state_complex32(
        numQubits, convertData.get());
  }
  auto convertData = convertToComplex<double>(data, numQubits);
  return __quantum__rt__qubit_allocate_array_with_state_complex64(
      numQubits, convertData.get());
}

/// @brief Once done, release the QIR qubit array
void __quantum__rt__qubit_release_array(Array *arr) {
  ScopedTraceWithContext("NVQIR::qubit_release_array", arr->size());
  for (std::size_t i = 0; i < arr->size(); i++) {
    auto arrayPtr = (*arr)[i];
    Qubit *idxVal = *reinterpret_cast<Qubit **>(arrayPtr);
    nvqir::getCircuitSimulatorInternal()->deallocate(idxVal->idx);
    delete idxVal;
  }
  delete arr;
  nvqir::ArrayTracker::getInstance().untrack(arr);
  return;
}

/// @brief Allocate a single QIR Qubit
Qubit *__quantum__rt__qubit_allocate() {
  ScopedTraceWithContext("NVQIR::allocate_qubit");
  __quantum__rt__initialize(0, nullptr);
  auto qubitIdx = nvqir::getCircuitSimulatorInternal()->allocateQubit();
  auto qubit = std::make_unique<Qubit>(qubitIdx);
  nvqir::allocatedSingleQubits.emplace_back(std::move(qubit));
  return nvqir::allocatedSingleQubits.back().get();
}

/// @brief Once done, release that qubit
void __quantum__rt__qubit_release(Qubit *q) {
  ScopedTraceWithContext("NVQIR::release_qubit");
  nvqir::getCircuitSimulatorInternal()->deallocate(q->idx);
  auto begin = nvqir::allocatedSingleQubits.begin();
  auto end = nvqir::allocatedSingleQubits.end();
  nvqir::allocatedSingleQubits.erase(
      std::remove_if(begin, end,
                     [&](std::unique_ptr<Qubit> &qq) { return q == qq.get(); }),
      end);
}

void __quantum__rt__deallocate_all(const std::size_t numQubits,
                                   const std::size_t *qubitIdxs) {
  std::vector<std::size_t> qubits(qubitIdxs, qubitIdxs + numQubits);
  nvqir::getCircuitSimulatorInternal()->deallocateQubits(qubits);
}

void __quantum__rt__bool_record_output(bool val, const char *label) {
  quantumRTGenericRecordOutput("BOOL", (val ? "true" : "false"), label);
}

void __quantum__rt__int_record_output(std::int64_t val, const char *label) {
  quantumRTGenericRecordOutput("INT", val, label);
}

void __quantum__rt__double_record_output(double val, const char *label) {
  quantumRTGenericRecordOutput("DOUBLE", val, label);
}

void __quantum__rt__tuple_record_output(std::uint64_t len, const char *label) {
  quantumRTGenericRecordOutput("TUPLE", len, label);
}

void __quantum__rt__array_record_output(std::uint64_t len, const char *label) {
  quantumRTGenericRecordOutput("ARRAY", len, label);
}

// Runtime helpers for logging a dynamic-size span of primitive values. These
// are called from kernels whose return type is a vector with a size that is
// only known at runtime (i.e. not a compile-time constant).
void __quantum__rt__bool_span_record_output(std::int8_t *data,
                                            std::int64_t count) {
  std::string arrLabel =
      std::string("array<i1 x ") + std::to_string(count) + ">";
  __quantum__rt__array_record_output(count, arrLabel.c_str());
  for (std::int64_t i = 0; i < count; ++i) {
    std::string elemLabel = std::string("[") + std::to_string(i) + "]";
    __quantum__rt__bool_record_output(data[i] != 0, elemLabel.c_str());
  }
}

/// The span of bits with the measurements they came from (or null).
void __quantum__qis__bool_span_record_output(std::int8_t *data,
                                             std::int64_t count,
                                             const std::int64_t *handles) {
  if (auto *context = cudaq::getExecutionContext();
      context && context->output) {
    for (std::int64_t i = 0; i < count; ++i) {
      std::int64_t qubit = -1;
      if (handles) {
        auto *r =
            reinterpret_cast<Result *>(static_cast<std::intptr_t>(handles[i]));
        if (auto iter = measRes2QB.find(r); iter != measRes2QB.end())
          qubit = static_cast<std::int64_t>(qubitToSizeT(iter->second));
      }
      std::string elemLabel = std::string("[") + std::to_string(i) + "]";
      context->output->recordBit(data[i] != 0, qubit, elemLabel.c_str());
    }
    return;
  }
  __quantum__rt__bool_span_record_output(data, count);
}

void __quantum__rt__int_span_record_output(std::int8_t *data,
                                           std::int64_t count,
                                           std::int32_t elemSizeBytes) {
  std::string typeStr = std::string("i") + std::to_string(elemSizeBytes * 8);
  std::string arrLabel =
      std::string("array<") + typeStr + " x " + std::to_string(count) + ">";
  __quantum__rt__array_record_output(count, arrLabel.c_str());
  for (std::int64_t i = 0; i < count; ++i) {
    std::string elemLabel = std::string("[") + std::to_string(i) + "]";
    std::int64_t val = 0;
    switch (elemSizeBytes) {
    case 1:
      val = static_cast<std::int64_t>(data[i]);
      break;
    case 2:
      val = static_cast<std::int64_t>(
          *reinterpret_cast<std::int16_t *>(data + i * 2));
      break;
    case 4:
      val = static_cast<std::int64_t>(
          *reinterpret_cast<std::int32_t *>(data + i * 4));
      break;
    case 8:
      val = *reinterpret_cast<std::int64_t *>(data + i * 8);
      break;
    default:
      throw std::runtime_error("int_span_record_output: unknown data kind.");
    }
    __quantum__rt__int_record_output(val, elemLabel.c_str());
  }
}

void __quantum__rt__float_span_record_output(std::int8_t *data,
                                             std::int64_t count,
                                             std::int32_t elemSizeBytes) {
  std::string typeStr = std::string("f") + std::to_string(elemSizeBytes * 8);
  std::string arrLabel =
      std::string("array<") + typeStr + " x " + std::to_string(count) + ">";
  __quantum__rt__array_record_output(count, arrLabel.c_str());
  for (std::int64_t i = 0; i < count; ++i) {
    std::string elemLabel = std::string("[") + std::to_string(i) + "]";
    double val = 0.0;
    switch (elemSizeBytes) {
    case 4:
      val = static_cast<double>(*reinterpret_cast<float *>(data + i * 4));
      break;
    case 8:
      val = *reinterpret_cast<double *>(data + i * 8);
      break;
    default:
      throw std::runtime_error("float_span_record_output: unknown data kind.");
    }
    __quantum__rt__double_record_output(val, elemLabel.c_str());
  }
}

static std::vector<std::size_t> safeArrayToVectorSizeT(Array *arr) {
  if (!arr)
    return {};
  return arrayToVectorSizeT(arr);
}

// This C ABI requires one value per control. In the C++ simulator API,
// empty values mean the gate acts only when every control qubit is |1>.
// The caller's values buffer need only remain valid until this call returns.
// Queued operations own copies of qubit identities and required values.
static std::vector<std::int32_t> readControlValues(Array *controls,
                                                   const std::int32_t *values,
                                                   std::int64_t valueCount) {
  if (valueCount < 0 || static_cast<std::uint64_t>(valueCount) !=
                            (controls ? controls->size() : 0)) {
    throw std::invalid_argument(
        "required control value count does not match control count");
  }
  if (valueCount == 0)
    return {};
  if (!values)
    throw std::invalid_argument(
        "required control values pointer is null for non-empty controls");
  std::vector<std::int32_t> result(values, values + valueCount);
  nvqir::CircuitSimulator::validateControlValues(controls->size(), result);
  return result;
}

#define ONE_QUBIT_QIS_FUNCTION(GATENAME)                                       \
  void QIS_FUNCTION_NAME(GATENAME)(Qubit * qubit) {                            \
    auto targetIdx = qubitToSizeT(qubit);                                      \
    ScopedTraceWithContext("NVQIR::" + std::string(#GATENAME), targetIdx);     \
    nvqir::getCircuitSimulatorInternal()->GATENAME(targetIdx);                 \
  }                                                                            \
  void QIS_FUNCTION_CTRL_NAME(GATENAME)(Array * ctrlQubits, Qubit * qubit) {   \
    auto ctrlIdxs = arrayToVectorSizeT(ctrlQubits);                            \
    auto targetIdx = qubitToSizeT(qubit);                                      \
    ScopedTraceWithContext("NVQIR::ctrl-" + std::string(#GATENAME), ctrlIdxs,  \
                           targetIdx);                                         \
    nvqir::getCircuitSimulatorInternal()->GATENAME(ctrlIdxs, targetIdx);       \
  }                                                                            \
  void QIS_FUNCTION_CTRL_VALUES_NAME(GATENAME)(                                \
      Array * ctrlQubits, const std::int32_t *requiredValues,                  \
      std::int64_t valueCount, Qubit *qubit) {                                 \
    auto values = readControlValues(ctrlQubits, requiredValues, valueCount);   \
    auto ctrlIdxs = safeArrayToVectorSizeT(ctrlQubits);                        \
    nvqir::getCircuitSimulatorInternal()->GATENAME(                            \
        ctrlIdxs, qubitToSizeT(qubit), values);                                \
  }                                                                            \
  void QIS_FUNCTION_BODY_NAME(GATENAME)(Qubit * qubit) {                       \
    QIS_FUNCTION_NAME(GATENAME)(qubit);                                        \
  }

ONE_QUBIT_QIS_FUNCTION(h);
ONE_QUBIT_QIS_FUNCTION(x);
ONE_QUBIT_QIS_FUNCTION(y);
ONE_QUBIT_QIS_FUNCTION(z);
ONE_QUBIT_QIS_FUNCTION(t);
ONE_QUBIT_QIS_FUNCTION(s);
ONE_QUBIT_QIS_FUNCTION(tdg);
ONE_QUBIT_QIS_FUNCTION(sdg);

void __quantum__qis__t__adj(Qubit *qubit) {
  auto targetIdx = qubitToSizeT(qubit);
  nvqir::getCircuitSimulatorInternal()->tdg(targetIdx);
}

void __quantum__qis__s__adj(Qubit *qubit) {
  auto targetIdx = qubitToSizeT(qubit);
  nvqir::getCircuitSimulatorInternal()->sdg(targetIdx);
}

#define ONE_QUBIT_PARAM_QIS_FUNCTION(GATENAME)                                 \
  void QIS_FUNCTION_NAME(GATENAME)(double param, Qubit *qubit) {               \
    auto targetIdx = qubitToSizeT(qubit);                                      \
    ScopedTraceWithContext("NVQIR::" + std::string(#GATENAME), param,          \
                           targetIdx);                                         \
    nvqir::getCircuitSimulatorInternal()->GATENAME(param, targetIdx);          \
  }                                                                            \
  void QIS_FUNCTION_BODY_NAME(GATENAME)(double param, Qubit *qubit) {          \
    QIS_FUNCTION_NAME(GATENAME)(param, qubit);                                 \
  }                                                                            \
  void QIS_FUNCTION_CTRL_NAME(GATENAME)(double param, Array *ctrlQubits,       \
                                        Qubit *qubit) {                        \
    auto ctrlIdxs = arrayToVectorSizeT(ctrlQubits);                            \
    auto targetIdx = qubitToSizeT(qubit);                                      \
    ScopedTraceWithContext("NVQIR::" + std::string(#GATENAME), param,          \
                           ctrlIdxs, targetIdx);                               \
    nvqir::getCircuitSimulatorInternal()->GATENAME(param, ctrlIdxs,            \
                                                   targetIdx);                 \
  }                                                                            \
  void QIS_FUNCTION_CTRL_VALUES_NAME(GATENAME)(                                \
      double param, Array *ctrlQubits, const std::int32_t *requiredValues,     \
      std::int64_t valueCount, Qubit *qubit) {                                 \
    auto values = readControlValues(ctrlQubits, requiredValues, valueCount);   \
    auto ctrlIdxs = safeArrayToVectorSizeT(ctrlQubits);                        \
    nvqir::getCircuitSimulatorInternal()->GATENAME(                            \
        param, ctrlIdxs, qubitToSizeT(qubit), values);                         \
  }

ONE_QUBIT_PARAM_QIS_FUNCTION(rx);
ONE_QUBIT_PARAM_QIS_FUNCTION(ry);
ONE_QUBIT_PARAM_QIS_FUNCTION(rz);
ONE_QUBIT_PARAM_QIS_FUNCTION(r1);

void __quantum__qis__swap(Qubit *q, Qubit *r) {
  auto qI = qubitToSizeT(q);
  auto rI = qubitToSizeT(r);
  ScopedTraceWithContext("NVQIR::swap", qI, rI);
  nvqir::getCircuitSimulatorInternal()->swap(qI, rI);
}

void __quantum__qis__swap__ctl(Array *ctrls, Qubit *q, Qubit *r) {
  auto ctrlIdxs = arrayToVectorSizeT(ctrls);
  auto qI = qubitToSizeT(q);
  auto rI = qubitToSizeT(r);
  nvqir::getCircuitSimulatorInternal()->swap(ctrlIdxs, qI, rI);
}

void __quantum__qis__swap__body(Qubit *q, Qubit *r) {
  __quantum__qis__swap(q, r);
}

void __nvqir__qis__swap__ctl_values(Array *ctrls,
                                    const std::int32_t *requiredValues,
                                    std::int64_t valueCount, Qubit *q,
                                    Qubit *r) {
  auto values = readControlValues(ctrls, requiredValues, valueCount);
  auto ctrlIdxs = safeArrayToVectorSizeT(ctrls);
  nvqir::getCircuitSimulatorInternal()->swap(ctrlIdxs, qubitToSizeT(q),
                                             qubitToSizeT(r), values);
}

void __quantum__qis__cphase(double d, Qubit *q, Qubit *r) {
  auto qI = qubitToSizeT(q);
  auto rI = qubitToSizeT(r);
  std::vector<std::size_t> ctrls{qI};
  nvqir::getCircuitSimulatorInternal()->r1(d, ctrls, rI);
}

void __quantum__qis__phased_rx(double theta, double phi, Qubit *q) {
  auto qI = qubitToSizeT(q);
  nvqir::getCircuitSimulatorInternal()->phased_rx(theta, phi, qI);
}

void __quantum__qis__phased_rx__body(double theta, double phi, Qubit *q) {
  __quantum__qis__phased_rx(theta, phi, q);
}

void __nvqir__qis__phased_rx__ctl_values(double theta, double phi, Array *ctrls,
                                         const std::int32_t *requiredValues,
                                         std::int64_t valueCount, Qubit *q) {
  auto values = readControlValues(ctrls, requiredValues, valueCount);
  auto ctrlIdxs = safeArrayToVectorSizeT(ctrls);
  nvqir::getCircuitSimulatorInternal()->phased_rx(theta, phi, ctrlIdxs,
                                                  qubitToSizeT(q), values);
}

void __nvqir__qis__u2__ctl_values(double phi, double lambda, Array *ctrls,
                                  const std::int32_t *requiredValues,
                                  std::int64_t valueCount, Qubit *q) {
  auto values = readControlValues(ctrls, requiredValues, valueCount);
  auto ctrlIdxs = safeArrayToVectorSizeT(ctrls);
  nvqir::getCircuitSimulatorInternal()->u2(phi, lambda, ctrlIdxs,
                                           qubitToSizeT(q), values);
}

auto u3_matrix = [](double theta, double phi, double lambda) {
  std::complex<double> i(0, 1.);
  std::vector<std::complex<double>> matrix{
      std::cos(theta / 2.), -std::exp(i * lambda) * std::sin(theta / 2.),
      std::exp(i * phi) * std::sin(theta / 2.),
      std::exp(i * (lambda + phi)) * std::cos(theta / 2.)};
  return matrix;
};

void __quantum__qis__u3(double theta, double phi, double lambda, Qubit *q) {
  auto qI = qubitToSizeT(q);
  nvqir::getCircuitSimulatorInternal()->u3(theta, phi, lambda, {}, qI);
}

void __quantum__qis__u3__ctl(double theta, double phi, double lambda,
                             Array *ctrls, Qubit *q) {
  auto ctrlIdxs = arrayToVectorSizeT(ctrls);
  auto qI = qubitToSizeT(q);
  nvqir::getCircuitSimulatorInternal()->u3(theta, phi, lambda, ctrlIdxs, qI);
}

// ASKME: Do we need `__quantum__qis__u3__body(...)`?

void __nvqir__qis__u3__ctl_values(double theta, double phi, double lambda,
                                  Array *ctrls,
                                  const std::int32_t *requiredValues,
                                  std::int64_t valueCount, Qubit *q) {
  auto values = readControlValues(ctrls, requiredValues, valueCount);
  auto ctrlIdxs = safeArrayToVectorSizeT(ctrls);
  nvqir::getCircuitSimulatorInternal()->u3(theta, phi, lambda, ctrlIdxs,
                                           qubitToSizeT(q), values);
}

void __quantum__qis__cnot(Qubit *q, Qubit *r) {
  auto qI = qubitToSizeT(q);
  auto rI = qubitToSizeT(r);
  ScopedTraceWithContext("NVQIR::cnot", qI, rI);
  std::vector<std::size_t> controls{qI};
  nvqir::getCircuitSimulatorInternal()->x(controls, rI);
}

void __quantum__qis__cnot__body(Qubit *q, Qubit *r) {
  auto qI = qubitToSizeT(q);
  auto rI = qubitToSizeT(r);
  ScopedTraceWithContext("NVQIR::cnot", qI, rI);
  std::vector<std::size_t> controls{qI};
  nvqir::getCircuitSimulatorInternal()->x(controls, rI);
}

void __quantum__qis__cz__body(Qubit *q, Qubit *r) {
  auto qI = qubitToSizeT(q);
  auto rI = qubitToSizeT(r);
  ScopedTraceWithContext("NVQIR::cz", qI, rI);
  std::vector<std::size_t> controls{qI};
  nvqir::getCircuitSimulatorInternal()->z(controls, rI);
}

void __quantum__qis__reset(Qubit *q) {
  auto qI = qubitToSizeT(q);
  if (auto *context = cudaq::getExecutionContext())
    if (auto *channel =
            dynamic_cast<cudaq::SampleOutputChannel *>(context->output.get()))
      channel->touch({qI});
  ScopedTraceWithContext("NVQIR::reset", qI);
  nvqir::getCircuitSimulatorInternal()->resetQubit(qI);
}

void __quantum__qis__reset__body(Qubit *q) { __quantum__qis__reset(q); }

Result *__quantum__qis__mz(Qubit *q) {
  auto qI = qubitToSizeT(q);
  ScopedTraceWithContext("NVQIR::mz", qI);
  auto b = nvqir::getCircuitSimulatorInternal()->mz(qI, "");
  return b ? ResultOne : ResultZero;
}

Result *__quantum__qis__mz__body(Qubit *q, Result *r) {
  measQB2Res[q] = r;
  measRes2QB[r] = q;
  auto qI = qubitToSizeT(q);
  ScopedTraceWithContext("NVQIR::mz", qI);
  auto b = nvqir::getCircuitSimulatorInternal()->mz(qI, "");
  measRes2Val[r] = b;
  return b ? ResultOne : ResultZero;
}

bool __quantum__qis__read_result__body(Result *result) {
  ScopedTraceWithContext("NVQIR::read_result");
  auto iter = measRes2Val.find(result);
  if (iter != measRes2Val.end())
    return iter->second;
  return ResultZeroVal;
}

bool __quantum__rt__read_result(Result *result) {
  return __quantum__qis__read_result__body(result);
}

Result *__quantum__qis__mz__to__register(Qubit *q, const char *name) {
  std::string regName(name);
  auto qI = qubitToSizeT(q);
  ScopedTraceWithContext("NVQIR::mz", qI, regName);
  auto b = nvqir::getCircuitSimulatorInternal()->mz(qI, regName);
  return b ? ResultOne : ResultZero;
}

// Handle-form measurement variant.
std::int64_t __quantum__qis__mz_handle__to__register(Qubit *q,
                                                     const char *name) {
  std::string regName(name);
  auto qI = qubitToSizeT(q);
  ScopedTraceWithContext("NVQIR::mz_handle", qI, regName);
  auto *sim = nvqir::getCircuitSimulatorInternal();
  auto b = sim->mz(qI, regName);
  auto idx = sim->getMeasureIndex();
  // The handle is the dense index of this measurement; record its chronological
  // measurement index.
  auto handle = static_cast<std::int64_t>(measHandle2Index.size());
  measHandle2Index.push_back(idx);
  Result *r = reinterpret_cast<Result *>(static_cast<std::intptr_t>(handle));
  measRes2QB[r] = q;
  measRes2Val[r] = b;
  return handle;
}

static void applyExpPauli(double theta, Array *ctrls, Array *qubits,
                          char *pauliWord,
                          const std::vector<std::int32_t> &controlValues = {}) {
  struct CLikeString {
    char *ptr = nullptr;
    std::int64_t length = 0;
  };
  auto *castedString = reinterpret_cast<CLikeString *>(pauliWord);
  std::string pauliWordStr(castedString->ptr, castedString->length);
  auto ctrlQubitsVec = safeArrayToVectorSizeT(ctrls);
  auto qubitsVec = arrayToVectorSizeT(qubits);
  nvqir::getCircuitSimulatorInternal()->applyExpPauli(
      theta, ctrlQubitsVec, qubitsVec, cudaq::spin_op::from_word(pauliWordStr),
      controlValues);
}

void __quantum__qis__exp_pauli(double theta, Array *qubits, char *pauliWord) {
  applyExpPauli(theta, nullptr, qubits, pauliWord);
}

void __quantum__qis__exp_pauli__ctl(double theta, Array *ctrls, Array *qubits,
                                    char *pauliWord) {
  applyExpPauli(theta, ctrls, qubits, pauliWord);
}

void __nvqir__qis__exp_pauli__ctl_values(double theta, Array *ctrls,
                                         const std::int32_t *requiredValues,
                                         std::int64_t valueCount, Array *qubits,
                                         char *pauliWord) {
  auto values = readControlValues(ctrls, requiredValues, valueCount);
  applyExpPauli(theta, ctrls, qubits, pauliWord, values);
}

void __quantum__qis__exp_pauli__body(double theta, Array *qubits,
                                     char *pauliWord) {
  return __quantum__qis__exp_pauli(theta, qubits, pauliWord);
}

/// The bool record of a kernel that can say where the bit came from: the handle
/// of the measurement (or -1). The launch decides what the record means.
void __quantum__qis__bool_record_output(bool val, const char *label,
                                        std::int64_t handle) {
  if (auto *context = cudaq::getExecutionContext();
      context && context->output) {
    std::int64_t qubit = -1;
    if (handle >= 0) {
      auto *r = reinterpret_cast<Result *>(static_cast<std::intptr_t>(handle));
      if (auto iter = measRes2QB.find(r); iter != measRes2QB.end())
        qubit = static_cast<std::int64_t>(qubitToSizeT(iter->second));
    }
    context->output->recordBit(val, qubit, label);
    return;
  }
  __quantum__rt__bool_record_output(val, label);
}

void __quantum__rt__result_record_output(Result *r, std::int8_t *name) {
  if (nvqir::getCircuitSimulatorInternal()->getExecutionContextType() ==
      cudaq::detail::ExecutionContextType::run) {

    std::string regName(reinterpret_cast<const char *>(name));
    auto qI = qubitToSizeT(measRes2QB[r]);
    auto b = nvqir::getCircuitSimulatorInternal()->mz(qI, regName);
    quantumRTGenericRecordOutput("RESULT", (b ? 1 : 0), regName.c_str());
    return;
  }

  // QIR codegen records a result after its measurement call. Resource
  // estimation has already counted that call and does not need the recording
  // path to measure the same qubit again.
  if (nvqir::resource_counter::is_active())
    return;

  if (name && qubitPtrIsIndex)
    __quantum__qis__mz__to__register(measRes2QB[r],
                                     reinterpret_cast<const char *>(name));
}

// Each `Result*` in the incoming buffer is the bit pattern of an `i64` measure
// handle. Handles produced by `mz_handle__to__register` are resolved through
// `measHandle2Index`; hand-written QIR that already uses chronological indices
// continues to pass those indices through unchanged.
static inline std::int64_t resultPtrToMeasureIndex(Result *r) {
  auto handle = static_cast<std::int64_t>(reinterpret_cast<std::intptr_t>(r));
  if (handle >= 0 &&
      handle < static_cast<std::int64_t>(measHandle2Index.size()))
    return measHandle2Index[handle];
  return handle;
}

// Validate the `(results, count)` pair from the QIR side and return the
// indices as `std::vector<std::int64_t>`.
static std::vector<std::int64_t> resultArrayToIndices(Result **results,
                                                      std::int64_t count) {
  if (count < 0)
    throw std::invalid_argument("QEC: count must be non-negative, got " +
                                std::to_string(count));
  if (count > 0 && !results)
    throw std::invalid_argument("QEC: results pointer is null with count=" +
                                std::to_string(count));
  std::vector<std::int64_t> indices;
  indices.reserve(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; i++)
    indices.push_back(resultPtrToMeasureIndex(results[i]));
  return indices;
}

void __quantum__qis__detector(Result **results, std::int64_t count) {
  auto indices = resultArrayToIndices(results, count);
  nvqir::getCircuitSimulatorInternal()->detector(indices.data(),
                                                 indices.size());
}

void __quantum__qis__logical_observable(Result **results, std::int64_t count,
                                        std::int64_t observable_index) {
  if (observable_index < 0)
    throw std::invalid_argument(
        std::string("QEC: `observable_index` must be non-negative, got ") +
        std::to_string(observable_index));
  auto indices = resultArrayToIndices(results, count);
  nvqir::getCircuitSimulatorInternal()->logical_observable(
      indices.data(), indices.size(),
      static_cast<std::size_t>(observable_index));
}

void __quantum__qis__pair_detectors(Result **prev_results,
                                    std::int64_t prev_count,
                                    Result **curr_results,
                                    std::int64_t curr_count) {
  if (prev_count != curr_count)
    throw std::invalid_argument(
        std::string("QEC: `pair_detectors` requires equal-length `prev` and "
                    "`curr` measurement arrays, got `prev_count`=") +
        std::to_string(prev_count) +
        " `curr_count`=" + std::to_string(curr_count));
  auto prev = resultArrayToIndices(prev_results, prev_count);
  auto curr = resultArrayToIndices(curr_results, curr_count);
  nvqir::getCircuitSimulatorInternal()->pair_detectors(prev.data(), curr.data(),
                                                       prev.size());
}

// It may not always be possible for the compiler to reduce a program fully to
// QIR. In such cases, code generation may elect to produce a trap in the
// kernel, which calls this function. The trap should explain the issue to the
// user and about the kernel when executed.
void __quantum__qis__trap(std::int64_t code) {
  if (code == 0) {
    CUDAQ_ERROR("could not autogenerate the adjoint of a kernel");
  } else if (code == 1) {
    CUDAQ_ERROR("unsupported return type from entry-point kernel");
  } else if (code == 2) {
    CUDAQ_ERROR("illegal execution of unreachable code");
  } else {
    CUDAQ_ERROR("code generation failure for target");
  }
}

void __quantum__qis__apply_kraus_channel_double(std::int64_t krausChannelKey,
                                                double *params,
                                                std::size_t numParams,
                                                Array *qubits) {

  auto *ctx = cudaq::getExecutionContext();
  if (!ctx)
    return;

  auto *noise = nvqir::getCircuitSimulatorInternal()->getNoiseModel();
  if (cudaq::isInTracerMode()) {
    std::vector<double> paramVec(params, params + numParams);
    std::vector<cudaq::QuditInfo> targets;
    for (std::size_t id : arrayToVectorSizeT(qubits))
      targets.emplace_back(2, id);
    auto key = static_cast<std::intptr_t>(krausChannelKey);
    std::string channelName("apply_noise");
    if (noise) {
      try {
        channelName = noise->get_channel(key, paramVec).get_type_name();
      } catch (...) {
      }
    }
    ctx->kernelTrace.appendNoiseInstruction(
        key, channelName, std::move(paramVec), {}, std::move(targets));
    return;
  }

  if (!noise)
    return cudaq::detail::warn(
        "apply_noise called but no noise model provided.");

  std::vector<double> paramVec(params, params + numParams);
  auto channel = noise->get_channel(krausChannelKey, paramVec);
  nvqir::getCircuitSimulatorInternal()->applyNoise(channel,
                                                   arrayToVectorSizeT(qubits));
}

static void
__quantum__qis__apply_kraus_channel_float(std::int64_t krausChannelKey,
                                          float *params, std::size_t numParams,
                                          Array *qubits) {

  auto *ctx = cudaq::getExecutionContext();
  if (!ctx)
    return;

  auto *noise = nvqir::getCircuitSimulatorInternal()->getNoiseModel();
  if (cudaq::isInTracerMode()) {
    std::vector<double> paramVec;
    paramVec.reserve(numParams);
    for (std::size_t i = 0; i < numParams; ++i)
      paramVec.push_back(static_cast<double>(params[i]));
    std::vector<cudaq::QuditInfo> targets;
    for (std::size_t id : arrayToVectorSizeT(qubits))
      targets.emplace_back(2, id);
    auto key = static_cast<std::intptr_t>(krausChannelKey);
    std::string channelName("apply_noise");
    if (noise) {
      try {
        channelName = noise->get_channel(key, paramVec).get_type_name();
      } catch (...) {
      }
    }
    ctx->kernelTrace.appendNoiseInstruction(
        key, channelName, std::move(paramVec), {}, std::move(targets));
    return;
  }

  if (!noise)
    return cudaq::detail::warn(
        "apply_noise called but no noise model provided.");

  std::vector<float> paramVec(params, params + numParams);
  auto channel = noise->get_channel(krausChannelKey, paramVec);
  nvqir::getCircuitSimulatorInternal()->applyNoise(channel,
                                                   arrayToVectorSizeT(qubits));
}

// The dataKind encoding is defined in QIRFunctionNames.h. 0 is float, 1 is
// double.
void __quantum__qis__apply_kraus_channel_generalized(
    std::int64_t dataKind, std::int64_t krausChannelKey, std::size_t numSpans,
    std::size_t numParams, std::size_t numTargets, ...) {
  va_list args;
  va_start(args, numTargets);

  auto vapplyKrausChannel = [&]<typename REAL>() {
    struct basic_span {
      REAL *_0;
      std::size_t _1;
    };

    REAL *params;
    std::size_t totalParams;

    // We assume either a span OR a list of REALs, but not both (for now).
    if (numSpans) {
      // 1a. A set of basic spans, `{ptr, i64}`. Pop the varargs and build the
      // spans.
      if (numSpans != 1)
        throw std::invalid_argument("Too many spans (> 1), not supported");
      basic_span *spans =
          reinterpret_cast<basic_span *>(alloca(numSpans * sizeof(basic_span)));
      for (std::size_t i = 0; i < numSpans; ++i) {
        auto *dataPtr = va_arg(args, REAL *);
        auto dataLen = va_arg(args, std::size_t);
        spans[i] = basic_span{dataPtr, dataLen};
      }

      // There can be only one.
      params = spans[0]._0;
      totalParams = spans[0]._1;
    } else {
      // 1b. A set of parameters. Pop the varargs as REAL values.
      params = reinterpret_cast<REAL *>(alloca(numParams * sizeof(REAL)));
      for (std::size_t i = 0; i < numParams; ++i) {
        auto *dblPtr = va_arg(args, REAL *);
        params[i] = *dblPtr;
      }

      totalParams = numParams;
    }

    // 2. A set of qubits. Pop the varargs as qubit* values.
    std::vector<Array *> qubits(numTargets);
    for (std::size_t i = 0; i < numTargets; ++i) {
      auto *qbPtr = va_arg(args, Array *);
      qubits[i] = qbPtr;
    }
    // There can be only one.
    Array *asArray = qubits[0];

    if constexpr (std::is_same_v<REAL, float>) {
      __quantum__qis__apply_kraus_channel_float(krausChannelKey, params,
                                                totalParams, asArray);
    } else {
      __quantum__qis__apply_kraus_channel_double(krausChannelKey, params,
                                                 totalParams, asArray);
    }
  };

  switch (dataKind) {
  case 0:
    vapplyKrausChannel.template operator()<float>();
    break;
  case 1:
    vapplyKrausChannel.template operator()<double>();
    break;
  default:
    throw std::runtime_error("apply_noise: unknown data kind.");
  }
  va_end(args);
}

namespace details {
struct FakeQubit {
  std::size_t id;
  bool negated;
};
static_assert(sizeof(FakeQubit) == sizeof(cudaq::qudit<2>) &&
              "FakeQubit must have the same memory layout as cudaq::qudit<>");
} // namespace details

std::vector<details::FakeQubit> *
__quantum__qis__convert_array_to_stdvector(Array *arr) {
  const std::size_t size = arr->size();
  std::vector<details::FakeQubit> *result =
      new std::vector<details::FakeQubit>(size);
  for (std::size_t i = 0; i < size; ++i) {
    (*result)[i].id = qubitToSizeT(*reinterpret_cast<Qubit **>((*arr)[i]));
    (*result)[i].negated = false;
  }
  return result;
}

void __quantum__qis__free_converted_stdvector(
    std::vector<details::FakeQubit> *veq) {
  delete veq;
}

static void
applyCustomUnitary(std::complex<double> *unitary, Array *controls,
                   Array *targets, const char *name, bool adjoint,
                   const std::vector<std::int32_t> &controlValues = {}) {
  auto ctrlsVec = safeArrayToVectorSizeT(controls);
  auto tgtsVec = arrayToVectorSizeT(targets);
  auto numQubits = tgtsVec.size();
  // 4^N matrix entries must fit in size_t; 4^32 == 2^64 overflows.
  if (numQubits >= 32)
    throw std::invalid_argument("Too many qubits (>=32), not supported");
  auto nToPowTwo = (1ULL << numQubits);
  auto numElements = nToPowTwo * nToPowTwo;
  std::vector<std::complex<double>> unitaryMatrix(unitary,
                                                  unitary + numElements);
  if (adjoint) {
    for (auto &element : unitaryMatrix)
      element = std::conj(element);
    for (std::size_t r = 0; r < nToPowTwo; ++r)
      for (std::size_t c = 0; c < r; ++c)
        std::swap(unitaryMatrix[r * nToPowTwo + c],
                  unitaryMatrix[c * nToPowTwo + r]);
  }
  nvqir::getCircuitSimulatorInternal()->applyCustomOperation(
      unitaryMatrix, ctrlsVec, tgtsVec, name, controlValues);
}

void __quantum__qis__custom_unitary(std::complex<double> *unitary,
                                    Array *controls, Array *targets,
                                    const char *name) {
  applyCustomUnitary(unitary, controls, targets, name, /*adjoint=*/false);
}

void __quantum__qis__custom_unitary__adj(std::complex<double> *unitary,
                                         Array *controls, Array *targets,
                                         const char *name) {
  applyCustomUnitary(unitary, controls, targets, name, /*adjoint=*/true);
}

void __nvqir__qis__custom_unitary__ctl_values(
    std::complex<double> *unitary, Array *controls,
    const std::int32_t *requiredValues, std::int64_t valueCount, Array *targets,
    const char *name) {
  auto values = readControlValues(controls, requiredValues, valueCount);
  applyCustomUnitary(unitary, controls, targets, name, /*adjoint=*/false,
                     values);
}

void __nvqir__qis__custom_unitary__adj__ctl_values(
    std::complex<double> *unitary, Array *controls,
    const std::int32_t *requiredValues, std::int64_t valueCount, Array *targets,
    const char *name) {
  auto values = readControlValues(controls, requiredValues, valueCount);
  applyCustomUnitary(unitary, controls, targets, name, /*adjoint=*/true,
                     values);
}

/// @brief Map an Array pointer containing Paulis to a vector of Paulis.
/// @param paulis
/// @return
static std::vector<Pauli> extractPauliTermIds(Array *paulis) {
  std::vector<Pauli> pauliIds;
  // size - 3 bc we don't want coeff.real coeff.imag or nterms
  for (std::size_t i = 0; i < paulis->size() - 3; ++i) {
    auto ptr = (*paulis)[i];
    double *casted_and_deref = reinterpret_cast<double *>(ptr);
    Pauli tmp = static_cast<Pauli>(*casted_and_deref);
    pauliIds.emplace_back(tmp);
  }
  return pauliIds;
}

/// @brief Implementation of first order trotterization
/// enables exp( i * angle * H), where H = Sum (PauliTensorProduct)
/// @param paulis
/// @param angle
/// @param qubits
void __quantum__qis__exp__body(Array *paulis, double angle, Array *qubits) {
  auto n_qubits = qubits->size();
  ScopedTraceWithContext("NVQIR::exp_body");

  // if identity, do nothing
  std::vector<int> test;
  for (std::size_t i = 0; i < paulis->size() - 1; i += n_qubits + 2) {
    for (std::size_t j = 0; j < n_qubits; j++) {
      auto ptr = (*paulis)[i + j];
      double *casted_and_deref = reinterpret_cast<double *>(ptr);
      int val = (int)*casted_and_deref;
      test.push_back(val);
    }
  }

  if (std::all_of(test.begin(), test.end(), [](int i) { return i == 0; })) {
    // do nothing since this is the ID term
    std::string msg = "Applying exp (i theta H), where H is the identity";
    msg += "(warning, no non-identity terms in H. Not applying exp())";
    CUDAQ_INFO(msg.c_str());
    return;
  }

  enum QISInstructionType { H, Rx, CX, Rz };
  using QISInstruction =
      std::tuple<QISInstructionType, std::vector<Qubit *>, double>;
  // Want to map logical qubit idxs to those in the qubits Array
  std::map<std::size_t, std::size_t> qubit_map;
  std::map<std::size_t, Qubit *> idx_to_qptr;
  for (std::size_t i = 0; i < n_qubits; i++) {
    Qubit *q = *reinterpret_cast<Qubit **>((*qubits)[i]);
    qubit_map.insert({i, q->idx});
    idx_to_qptr.insert({q->idx, q});
  }

  // size -1 bc last element is NTERMS
  for (std::size_t i = 0; i < paulis->size() - 1; i += n_qubits + 2) {
    std::vector<QISInstruction> basis_back;
    std::vector<std::size_t> qIdxs;

    for (std::size_t j = 0; j < n_qubits; j++) {
      // Get what type of pauli this is
      auto ptr = (*paulis)[i + j];
      double *casted_and_deref = reinterpret_cast<double *>(ptr);
      int val = (int)*casted_and_deref;
      qIdxs.push_back(qubit_map[j]);

      // Get the Qubit pointer
      Qubit *q = idx_to_qptr[qubit_map[j]];
      if (val == 1) {

        nvqir::getCircuitSimulatorInternal()->h(q->idx);
        basis_back.emplace_back(std::make_tuple(QISInstructionType::H,
                                                std::vector<Qubit *>{q}, 0.0));
      } else if (val == 3) {
        double param = M_PI / 2.;
        nvqir::getCircuitSimulatorInternal()->rx(param, q->idx);
        basis_back.emplace_back(std::make_tuple(
            QISInstructionType::Rx, std::vector<Qubit *>{q}, -M_PI / 2.));
      }
    }

    std::vector<std::vector<int>> cnot_pairs(
        2, std::vector<int>(qIdxs.size() - 1));
    for (std::size_t i = 0; i < qIdxs.size() - 1; i++) {
      cnot_pairs[0][i] = qIdxs[i];
    }
    for (std::size_t i = 0; i < qIdxs.size() - 1; i++) {
      cnot_pairs[1][i] = qIdxs[i + 1];
    }

    std::vector<QISInstruction> cnot_back;
    for (std::size_t i = 0; i < qIdxs.size() - 1; i++) {
      auto c = cnot_pairs[0][i];
      auto t = cnot_pairs[1][i];
      auto q1 = idx_to_qptr[c];
      auto q2 = idx_to_qptr[t];
      std::vector<std::size_t> controls{(q1->idx)};
      nvqir::getCircuitSimulatorInternal()->x(controls, q2->idx);
    }

    for (int i = qIdxs.size() - 2; i >= 0; i--) {
      auto c = cnot_pairs[0][i];
      auto t = cnot_pairs[1][i];
      auto q1 = idx_to_qptr[c];
      auto q2 = idx_to_qptr[t];

      cnot_back.emplace_back(std::make_tuple(
          QISInstructionType::CX, std::vector<Qubit *>{q1, q2}, 0.0));
    }

    auto ptr = (*paulis)[i + n_qubits];
    double *casted_and_deref_real = reinterpret_cast<double *>(ptr);
    ptr = (*paulis)[i + n_qubits + 1];
    double *casted_and_deref_imag = reinterpret_cast<double *>(ptr);

    std::complex<double> coeff(*casted_and_deref_real, *casted_and_deref_imag);
    double param = coeff.real() * angle;
    nvqir::getCircuitSimulatorInternal()->rz(param,
                                             idx_to_qptr[qIdxs.back()]->idx);

    for (auto cxb : cnot_back) {
      auto qs = std::get<1>(cxb);
      std::vector<std::size_t> controls{(qs[0]->idx)};
      nvqir::getCircuitSimulatorInternal()->x(controls, qs[1]->idx);
    }

    for (auto bb : basis_back) {
      auto type = std::get<0>(bb);
      auto qs = std::get<1>(bb);
      auto ps = std::get<2>(bb);
      if (type == QISInstructionType::H) {
        nvqir::getCircuitSimulatorInternal()->h(qs[0]->idx);
      } else {
        nvqir::getCircuitSimulatorInternal()->rx(ps, qs[0]->idx);
      }
    }
  }
}

/// @brief Cleanup an result maps at the end of a QIR program to avoid leaking
/// results into the next program.
void __quantum__rt__clear_result_maps() {
  measQB2Res.clear();
  measRes2QB.clear();
  measRes2Val.clear();
  measHandle2Index.clear();
}

static void validateInvokeOperandCounts(std::size_t numRotationOperands,
                                        std::size_t numTargetOperands) {
  if (numRotationOperands > 3)
    throw std::runtime_error("Invoke has invalid number of rotations.");
  if (numTargetOperands < 1 || numTargetOperands > 2)
    throw std::runtime_error("Invoke has invalid number of targets.");
}

/// Packs \p numControlOperands control operands into one Array. A nonzero
/// \p isArrayAndLength entry marks an Array of that length, and zero marks a
/// Qubit. With \p operandValues, \p controlValues receives the value of each
/// operand once per qubit that the operand holds.
static std::unique_ptr<Array>
packControls(std::size_t numControlOperands, std::size_t *isArrayAndLength,
             Qubit **controls, const std::vector<std::int32_t> *operandValues,
             std::vector<std::int32_t> &controlValues) {
  std::size_t numControls = 0;
  for (std::size_t i = 0; i < numControlOperands; i++)
    numControls += isArrayAndLength[i] ? isArrayAndLength[i] : 1;

  // Create the Control Array *, This should
  // be deallocated upon function exit.
  auto ctrlArray = std::make_unique<Array>(numControls, sizeof(std::size_t));
  if (operandValues)
    controlValues.reserve(numControls);

  // Register values expand beside their qubits so mixed scalar and register
  // operands retain their original control/value pairing.
  for (std::size_t counter = 0, i = 0; i < numControlOperands; i++) {
    if (operandValues)
      controlValues.insert(controlValues.end(),
                           isArrayAndLength[i] ? isArrayAndLength[i] : 1,
                           (*operandValues)[i]);
    if (auto numQubitsInArray = isArrayAndLength[i]) {
      // this is an array
      Array *array = reinterpret_cast<Array *>(controls[i]);
      for (std::size_t k = 0; k < numQubitsInArray; k++) {
        auto qubitK = __quantum__rt__array_get_element_ptr_1d(array, k);
        Qubit **ctrliRawPtr =
            reinterpret_cast<Qubit **>(__quantum__rt__array_get_element_ptr_1d(
                ctrlArray.get(), counter++));
        *ctrliRawPtr = *reinterpret_cast<Qubit **>(qubitK);
      }
    } else {
      // this is a qubit
      Qubit *ctrli = controls[i];
      Qubit **ctrliRawPtr = reinterpret_cast<Qubit **>(
          __quantum__rt__array_get_element_ptr_1d(ctrlArray.get(), counter++));
      *ctrliRawPtr = ctrli;
    }
  }
  return ctrlArray;
}

/// This is the generalized version of invoke that does not use a va_list
/// argument. It provides a general interface to allow invoking a general
/// quantum operation, which may contain some number of rotation arguments
/// (double), control arguments (either qubits or arrays), and target arguments
/// (qubits). \p numRotationOperands must be no more than 3, and
/// \p numTargetOperands must be 1 or 2. The arguments are passed as
/// arrays (built by the caller on the stack) as: \p params, \p controls, and \p
/// targets. \p isArrayAndLength is a buffer used to determine the type of the
/// control arguments and must be present if \p numControlOperands is non-zero.
/// The length of \p isArrayAndLength must also be \p numControlOperands.
/// A non-null \p operandValues selects the callback ABI with values and count,
/// even when there are no controls. Null selects the legacy callback ABI.
static void commonInvokeWithRotationsControlsTargets(
    std::size_t numRotationOperands, double *params,
    std::size_t numControlOperands, std::size_t *isArrayAndLength,
    Qubit **controls, std::size_t numTargetOperands, Qubit **targets,
    void (*QISFunction)(),
    const std::vector<std::int32_t> *operandValues = nullptr) {
  validateInvokeOperandCounts(numRotationOperands, numTargetOperands);
  assert(numRotationOperands == 0 || params);
  assert(numControlOperands == 0 || (isArrayAndLength && controls));
  assert(numTargetOperands && targets);

  std::vector<std::int32_t> controlValues;
  auto ctrlArray = packControls(numControlOperands, isArrayAndLength, controls,
                                operandValues, controlValues);

  const auto invoke = [&](auto... rotations) {
    if (operandValues) {
      const auto count = static_cast<std::int64_t>(controlValues.size());
      if (numTargetOperands == 1)
        reinterpret_cast<void (*)(decltype(rotations)..., Array *,
                                  const std::int32_t *, std::int64_t, Qubit *)>(
            QISFunction)(rotations..., ctrlArray.get(), controlValues.data(),
                         count, targets[0]);
      else
        reinterpret_cast<void (*)(decltype(rotations)..., Array *,
                                  const std::int32_t *, std::int64_t, Qubit *,
                                  Qubit *)>(QISFunction)(
            rotations..., ctrlArray.get(), controlValues.data(), count,
            targets[0], targets[1]);
    } else {
      if (numTargetOperands == 1)
        reinterpret_cast<void (*)(decltype(rotations)..., Array *, Qubit *)>(
            QISFunction)(rotations..., ctrlArray.get(), targets[0]);
      else
        reinterpret_cast<void (*)(decltype(rotations)..., Array *, Qubit *,
                                  Qubit *)>(QISFunction)(
            rotations..., ctrlArray.get(), targets[0], targets[1]);
    }
  };
  switch (numRotationOperands) {
  case 0:
    invoke();
    break;
  case 1:
    invoke(params[0]);
    break;
  case 2:
    invoke(params[0], params[1]);
    break;
  case 3:
    invoke(params[0], params[1], params[2]);
    break;
  }
}

void generalizedInvokeWithRotationsControlsTargets(
    std::size_t numRotationOperands, std::size_t numControlArrayOperands,
    std::size_t numControlQubitOperands, std::size_t numTargetOperands,
    void (*QISFunction)(...), ...) {
  const std::size_t totalControls =
      numControlArrayOperands + numControlQubitOperands;
  double parameters[numRotationOperands];
  std::size_t arrayAndLength[totalControls];
  Qubit *controls[totalControls];
  Qubit *targets[numTargetOperands];
  std::size_t i;
  std::size_t numPackedControls = 0;
  va_list args;
  va_start(args, QISFunction);
  for (i = 0; i < numRotationOperands; ++i)
    parameters[i] = va_arg(args, double);
  for (i = 0; i < numControlArrayOperands; ++i) {
    const auto length = va_arg(args, std::size_t);
    auto *controlArray = va_arg(args, Qubit *);
    // Zero marks a scalar in the common helper, so omit empty arrays.
    if (length == 0) {
      continue;
    }
    arrayAndLength[numPackedControls] = length;
    controls[numPackedControls++] = controlArray;
  }
  for (i = 0; i < numControlQubitOperands; ++i) {
    arrayAndLength[numPackedControls] = 0;
    controls[numPackedControls++] = va_arg(args, Qubit *);
  }
  for (i = 0; i < numTargetOperands; ++i)
    targets[i] = va_arg(args, Qubit *);
  va_end(args);

  commonInvokeWithRotationsControlsTargets(
      numRotationOperands, parameters, numPackedControls, arrayAndLength,
      controls, numTargetOperands, targets,
      reinterpret_cast<void (*)()>(QISFunction));
}

// The control-value invokers take one control-polarity mask word per this many
// control operands. `ConvertToQIRAPI.cpp` emits the same width.
static constexpr std::size_t invokeMaskWordBits = 64;

static constexpr std::size_t
numInvokeMaskWords(std::size_t numControlOperands) {
  return (numControlOperands + invokeMaskWordBits - 1) / invokeMaskWordBits;
}

/// Reads the control-polarity mask words of a control-value invoker. Bit k
/// marks control operand k, counting arrays first, as requiring |0> on every
/// qubit it holds.
static void readControlMask(va_list &args, std::size_t numControlOperands,
                            std::uint64_t *openMask) {
  for (std::size_t i = 0; i < numInvokeMaskWords(numControlOperands); ++i)
    openMask[i] = static_cast<std::uint64_t>(va_arg(args, std::int64_t));
}

/// Reads \p numControlArrayOperands (std::size_t length, Array *) pairs, then
/// \p numControlQubitOperands Qubit *, as the legacy invoker does. \p values
/// receives the required value of each operand from \p openMask. Returns the
/// number of operands written, which excludes empty arrays.
static std::size_t
readControlOperands(va_list &args, std::size_t numControlArrayOperands,
                    std::size_t numControlQubitOperands,
                    const std::uint64_t *openMask, std::size_t *arrayAndLength,
                    Qubit **controls, std::vector<std::int32_t> &values) {
  const auto requiredValue = [&](std::size_t operand) -> std::int32_t {
    const auto word = openMask[operand / invokeMaskWordBits];
    return (word >> (operand % invokeMaskWordBits)) & 1 ? 0 : 1;
  };
  std::size_t numPackedControls = 0;
  for (std::size_t i = 0; i < numControlArrayOperands; ++i) {
    const auto length = va_arg(args, std::size_t);
    auto *controlArray = va_arg(args, Qubit *);
    // Zero marks a scalar in the common helper, so omit empty arrays.
    if (length == 0) {
      continue;
    }
    arrayAndLength[numPackedControls] = length;
    controls[numPackedControls++] = controlArray;
    values.push_back(requiredValue(i));
  }
  for (std::size_t i = 0; i < numControlQubitOperands; ++i) {
    arrayAndLength[numPackedControls] = 0;
    controls[numPackedControls++] = va_arg(args, Qubit *);
    values.push_back(requiredValue(numControlArrayOperands + i));
  }
  return numPackedControls;
}

/// Version 2 of generalizedInvokeWithRotationsControlsTargets adds control
/// values. One std::int64_t mask word per 64 control operands precedes the
/// rotations. Bit k marks control operand k, counting arrays first, as
/// requiring |0> on every qubit it holds. \p QISFunction is a
/// `__nvqir__qis__<gate>__ctl_values` function. It receives the packed
/// controls, their std::int32_t required values, and their std::int64_t count
/// between its rotations and targets, and it must copy these buffers if it
/// defers execution.
void generalizedInvokeWithRotationsControlsTargets_v2(
    std::size_t numRotationOperands, std::size_t numControlArrayOperands,
    std::size_t numControlQubitOperands, std::size_t numTargetOperands,
    void (*QISFunction)(...), ...) {
  const std::size_t totalControls =
      numControlArrayOperands + numControlQubitOperands;
  std::uint64_t openMask[numInvokeMaskWords(totalControls)];
  double parameters[numRotationOperands];
  std::size_t arrayAndLength[totalControls];
  Qubit *controls[totalControls];
  Qubit *targets[numTargetOperands];
  std::vector<std::int32_t> values;
  values.reserve(totalControls);
  va_list args;
  va_start(args, QISFunction);
  readControlMask(args, totalControls, openMask);
  for (std::size_t i = 0; i < numRotationOperands; ++i)
    parameters[i] = va_arg(args, double);
  const auto numPackedControls = readControlOperands(
      args, numControlArrayOperands, numControlQubitOperands, openMask,
      arrayAndLength, controls, values);
  for (std::size_t i = 0; i < numTargetOperands; ++i)
    targets[i] = va_arg(args, Qubit *);
  va_end(args);

  commonInvokeWithRotationsControlsTargets(
      numRotationOperands, parameters, numPackedControls, arrayAndLength,
      controls, numTargetOperands, targets,
      reinterpret_cast<void (*)()>(QISFunction), &values);
}

/// Reads the mask words and control operands that the custom-operation
/// invokers take after their fixed arguments, and packs the controls.
/// \p controlValues receives one required value per control qubit.
static std::unique_ptr<Array>
readPackedControls(va_list &args, std::size_t numControlArrayOperands,
                   std::size_t numControlQubitOperands,
                   std::vector<std::int32_t> &controlValues) {
  const std::size_t totalControls =
      numControlArrayOperands + numControlQubitOperands;
  std::uint64_t openMask[numInvokeMaskWords(totalControls)];
  std::size_t arrayAndLength[totalControls];
  Qubit *controls[totalControls];
  std::vector<std::int32_t> values;
  values.reserve(totalControls);
  readControlMask(args, totalControls, openMask);
  const auto numPackedControls = readControlOperands(
      args, numControlArrayOperands, numControlQubitOperands, openMask,
      arrayAndLength, controls, values);
  return packControls(numPackedControls, arrayAndLength, controls, &values,
                      controlValues);
}

/// The varargs are the controls of
/// generalizedInvokeWithRotationsControlsTargets_v2: its mask words,
/// \p numControlArrayOperands (std::size_t length, Array *) pairs, then
/// \p numControlQubitOperands Qubit *. \p QISFunction selects the forward or
/// adjoint operation, and it must copy the packed controls and values if it
/// defers execution.
void invokeCustomUnitaryWithControlValues(
    std::size_t numControlArrayOperands, std::size_t numControlQubitOperands,
    std::complex<double> *unitary, Array *targets, const char *name,
    void (*QISFunction)(std::complex<double> *, Array *, const std::int32_t *,
                        std::int64_t, Array *, const char *),
    ...) {
  std::vector<std::int32_t> controlValues;
  va_list args;
  va_start(args, QISFunction);
  auto ctrlArray = readPackedControls(args, numControlArrayOperands,
                                      numControlQubitOperands, controlValues);
  va_end(args);
  QISFunction(unitary, ctrlArray.get(), controlValues.data(),
              static_cast<std::int64_t>(controlValues.size()), targets, name);
}

/// The varargs are controls in the layout of
/// invokeCustomUnitaryWithControlValues.
/// __nvqir__qis__exp_pauli__ctl_values copies these temporary buffers before
/// returning.
void invokeExpPauliWithControlValues(std::size_t numControlArrayOperands,
                                     std::size_t numControlQubitOperands,
                                     double theta, Array *targets,
                                     char *pauliWord, ...) {
  std::vector<std::int32_t> controlValues;
  va_list args;
  va_start(args, pauliWord);
  auto ctrlArray = readPackedControls(args, numControlArrayOperands,
                                      numControlQubitOperands, controlValues);
  va_end(args);
  __nvqir__qis__exp_pauli__ctl_values(
      theta, ctrlArray.get(), controlValues.data(),
      static_cast<std::int64_t>(controlValues.size()), targets, pauliWord);
}

/// @brief Utility function used by Quake->QIR to invoke a QIR QIS function
/// with a variadic list of control qubits.
void invokeWithControlQubits(const std::size_t numControlOperands,
                             void (*QISFunction)(Array *, Qubit *), ...) {
  // Start up the variadic arg processing
  va_list args;
  va_start(args, QISFunction);
  Qubit *targets[1];
  auto **controls =
      reinterpret_cast<Qubit **>(alloca(numControlOperands * sizeof(Qubit *)));
  auto *isArrayAndLength = reinterpret_cast<std::size_t *>(
      alloca(numControlOperands * sizeof(std::size_t)));
  for (std::size_t i = 0; i < numControlOperands; ++i) {
    controls[i] = va_arg(args, Qubit *);
    isArrayAndLength[i] = 0;
  }
  targets[0] = va_arg(args, Qubit *);
  va_end(args);

  // Invoke the function
  commonInvokeWithRotationsControlsTargets(
      /*rotations=*/0, nullptr, numControlOperands, isArrayAndLength, controls,
      /*targets=*/1, targets, reinterpret_cast<void (*)()>(QISFunction));
}

/// @brief Utility function used by Quake->QIR to invoke a QIR QIS function with
/// a variadic list of "quantum" arguments, where the control arguments can be
/// either Array or Qubit types.
void invokeWithControlRegisterOrQubits(std::size_t numControlOperands,
                                       std::size_t *isArrayAndLength,
                                       std::size_t numTargetOperands,
                                       void (*QISFunction)(Array *, Qubit *),
                                       ...) {
  va_list args;
  va_start(args, QISFunction);
  Qubit *targets[2];
  auto **controls =
      reinterpret_cast<Qubit **>(alloca(numControlOperands * sizeof(Qubit *)));
  for (std::size_t i = 0; i < numControlOperands; ++i)
    controls[i] = va_arg(args, Qubit *);
  assert(numTargetOperands >= 1 && numTargetOperands <= 2);
  targets[0] = va_arg(args, Qubit *);
  if (numTargetOperands == 2)
    targets[1] = va_arg(args, Qubit *);
  va_end(args);
  commonInvokeWithRotationsControlsTargets(
      /*rotations=*/0, nullptr, numControlOperands, isArrayAndLength, controls,
      numTargetOperands, targets, reinterpret_cast<void (*)()>(QISFunction));
}

/// @brief Utility function used by Quake->QIR to invoke a QIR QIS function with
/// a variadic list of "quantum" arguments, where the control arguments can be
/// either Array or Qubit types. This function is to be used for controlled
/// rotations.
void invokeRotationWithControlQubits(
    double param, const std::size_t numControlOperands,
    std::size_t *isArrayAndLength,
    void (*QISFunction)(double, Array *, Qubit *), ...) {
  va_list args;
  va_start(args, QISFunction);
  double params[1] = {param};
  Qubit *targets[1];
  auto **controls =
      reinterpret_cast<Qubit **>(alloca(numControlOperands * sizeof(Qubit *)));
  for (std::size_t i = 0; i < numControlOperands; ++i)
    controls[i] = va_arg(args, Qubit *);
  targets[0] = va_arg(args, Qubit *);
  va_end(args);
  commonInvokeWithRotationsControlsTargets(
      /*rotations=*/1, params, numControlOperands, isArrayAndLength, controls,
      /*targets=*/1, targets, reinterpret_cast<void (*)()>(QISFunction));
}

/// @brief Utility function same as `invokeRotationWithControlQubits`, but used
/// for U3 controlled rotations.
void invokeU3RotationWithControlQubits(
    double theta, double phi, double lambda,
    const std::size_t numControlOperands, std::size_t *isArrayAndLength,
    void (*QISFunction)(double, double, double, Array *, Qubit *), ...) {
  va_list args;
  va_start(args, QISFunction);
  double params[3] = {theta, phi, lambda};
  Qubit *targets[1];
  auto **controls =
      reinterpret_cast<Qubit **>(alloca(numControlOperands * sizeof(Qubit *)));
  for (std::size_t i = 0; i < numControlOperands; ++i)
    controls[i] = va_arg(args, Qubit *);
  targets[0] = va_arg(args, Qubit *);
  va_end(args);
  commonInvokeWithRotationsControlsTargets(
      /*rotations=*/3, params, numControlOperands, isArrayAndLength, controls,
      /*targets=*/1, targets, reinterpret_cast<void (*)()>(QISFunction));
}
}
