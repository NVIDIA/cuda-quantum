/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "QDMIQPU.h"
#include "QDMIClient.h"
#include "common/JobResultRetriever.h"
#include "common/KernelExecution.h"
#include "common/RuntimeTarget.h"
#include "cudaq_internal/compiler/CompiledModuleHelper.h"
#include "nlohmann/json.hpp"
#include "qdmi/Compiler.h"
#include "qdmi/driver/Session.h"
#include "cudaq/platform.h"
#include "cudaq/platform/qpu_utils.h"
#include "cudaq/runtime/logger/logger.h"
#include "llvm/ADT/ScopeExit.h"

#include <algorithm>
#include <array>
#include <future>
#include <optional>
#include <span>
#include <vector>

namespace cudaq {
namespace {
using detail::ExecutionContextType;
using qdmi::check;
using qdmi::query;
using Job = std::unique_ptr<QDMI_Job_impl_d, decltype(&QDMI_job_free)>;

struct Device {
  std::string id;
  std::unique_ptr<QDMI_Session_impl_d, decltype(&QDMI_session_free)> session{
      nullptr, QDMI_session_free};
  QDMI_Device handle = nullptr;

  explicit Device(std::string deviceId) : id(std::move(deviceId)) {
    QDMI_Session raw = nullptr;
    auto status = MQT_CORE_QDMI_driver_session_alloc_for_device_v1(
        id.c_str(), 0, nullptr, &raw);
    session.reset(raw);
    check(status, "Opening QDMI device '" + id + "'");
    check(QDMI_session_init(raw), "Initializing QDMI device '" + id + "'");
    std::size_t size = 0;
    check(QDMI_session_query_session_property(raw,
                                              QDMI_SESSION_PROPERTY_DEVICES,
                                              sizeof(handle), &handle, &size),
          "Reading selected QDMI device");
    if (size != sizeof(handle) || !handle)
      throw std::runtime_error(
          "The selected QDMI session must contain one device.");
  }
};

struct Readout {
  std::string name;
  std::vector<std::size_t> slots;
  // Schema 1 projected only full-width device output; compact rows used the
  // CUDA-Q routing permutation directly.
  std::optional<std::vector<std::size_t>> legacyCompactOrder;
  std::size_t rawWidth = SIZE_MAX;
};

void to_json(nlohmann::json &json, const Readout &output) {
  json = {{"name", output.name},
          {"slots", output.slots},
          {"rawWidth", output.rawWidth}};
}

void from_json(const nlohmann::json &json, Readout &output) {
  json.at("name").get_to(output.name);
  json.at("slots").get_to(output.slots);
  output.rawWidth = json.value("rawWidth", SIZE_MAX);
}

// The CUDA-Q OpenQASM emitter combines measurements into one register.
// Its metadata identifies the measured subset in CUDA-Q allocation order.
Readout readoutFor(const KernelExecution &code, ExecutionContextType type) {
  Readout output{type == ExecutionContextType::observe ? code.name
                                                       : GlobalRegisterName,
                 {},
                 std::nullopt};
  const auto &names = code.output_names.get();
  if (names.empty()) {
    output.slots = code.mapping_reorder_idx;
    return output;
  }
  for (const auto &entry : names.at(0))
    output.slots.push_back(entry.at(1).at(0).get<std::size_t>());
  std::ranges::sort(output.slots);
  if (!code.mapping_reorder_idx.empty()) {
    auto physical = std::move(output.slots);
    for (auto index : code.mapping_reorder_idx)
      output.slots.push_back(physical.at(index));
  }
  return output;
}

std::optional<QDMI_Program_Format> requestedFormat(const std::string &name) {
  if (name == "auto")
    return std::nullopt;
  static const std::map<std::string, QDMI_Program_Format> formats{
      {"qasm2", QDMI_PROGRAM_FORMAT_QASM2},
      {"qasm3", QDMI_PROGRAM_FORMAT_QASM3},
      {"iqm-json", QDMI_PROGRAM_FORMAT_IQMJSON},
      {"qir-base-module", QDMI_PROGRAM_FORMAT_QIRBASEMODULE},
      {"qir-base-string", QDMI_PROGRAM_FORMAT_QIRBASESTRING},
      {"qir-adaptive-module", QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE},
      {"qir-adaptive-string", QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING}};
  if (auto it = formats.find(name); it != formats.end())
    return it->second;
  throw std::runtime_error("Unknown QDMI program format '" + name + "'.");
}

struct JobResults {
  Job job;
  std::vector<Readout> outputs;
};

// Read exactly count comma-separated rows, preserving empty rows and allowing
// the optional trailing comma used by QDMI devices.
template <class Consume>
void readRows(std::string_view rows, std::size_t count, Consume consume) {
  for (std::size_t i = 0; i < count; ++i) {
    auto end = rows.find(',');
    consume(rows.substr(0, end), i);
    if (end == rows.npos) {
      if (i + 1 != count)
        throw std::runtime_error("QDMI returned too few result rows.");
      return;
    }
    rows.remove_prefix(end + 1);
  }
  if (!rows.empty())
    throw std::runtime_error("QDMI returned too many result rows.");
}

ExecutionResult readResult(QDMI_Job job, std::size_t index,
                           const Readout &output, std::size_t shots,
                           bool bitZeroRight) {
  auto resultBuffer = [&]<class Buffer>(QDMI_Job_Result kind) {
    return query<Buffer>(
        [&](std::size_t n, void *data, std::size_t *size) {
          return QDMI_job_get_results(job, index, kind, n, data, size);
        },
        "Reading QDMI job results");
  };

  std::optional<std::size_t> width;
  auto decode = [&](std::string_view row) {
    std::string bits(row);
    std::erase(bits, ' ');
    if (!width)
      width = output.rawWidth == SIZE_MAX ? bits.size() : output.rawWidth;
    if (bits.size() != *width || bits.find_first_not_of("01") != bits.npos)
      throw std::runtime_error("Invalid binary QDMI result.");
    if (bitZeroRight)
      std::ranges::reverse(bits);
    const auto &slots =
        output.legacyCompactOrder && bits.size() == output.slots.size()
            ? *output.legacyCompactOrder
            : output.slots;
    if (slots.empty())
      return bits;
    std::string result;
    result.reserve(slots.size());
    for (auto slot : slots)
      result.push_back(slot == SIZE_MAX ? '0' : bits.at(slot));
    return result;
  };

  ExecutionResult result(output.name);
  if (auto rows = resultBuffer.template operator()<std::string>(
          QDMI_JOB_RESULT_SHOTS)) {
    result.sequentialData.reserve(shots);
    readRows(*rows, shots, [&](auto row, auto) {
      auto &bits = result.sequentialData.emplace_back(decode(row));
      ++result.counts[bits];
    });
  } else {
    auto keys = resultBuffer.template operator()<std::string>(
        QDMI_JOB_RESULT_HIST_KEYS);
    auto counts = resultBuffer.template operator()<std::vector<std::size_t>>(
        QDMI_JOB_RESULT_HIST_VALUES);
    if (!keys || !counts)
      throw std::runtime_error(
          "QDMI device provides neither shots nor a histogram.");
    std::size_t remaining = shots;
    readRows(*keys, counts->size(), [&](auto row, auto i) {
      auto n = (*counts)[i];
      if (n > remaining)
        throw std::runtime_error(
            "QDMI histogram exceeds the requested shot count.");
      remaining -= n;
      result.counts[decode(row)] += n;
    });
    if (remaining)
      throw std::runtime_error("Incomplete QDMI histogram.");
  }
  return result;
}

sample_result collect(const std::vector<JobResults> &jobs, std::size_t shots,
                      bool bitZeroRight) {
  sample_result result;
  for (const auto &[job, outputs] : jobs) {
    check(QDMI_job_wait(job.get(), 0), "Waiting for QDMI job");
    QDMI_Job_Status status;
    check(QDMI_job_check(job.get(), &status), "Checking QDMI job");
    if (status != QDMI_JOB_STATUS_DONE)
      throw std::runtime_error(status == QDMI_JOB_STATUS_CANCELED
                                   ? "QDMI job was canceled."
                                   : "QDMI job failed.");
    for (std::size_t i = 0; i < outputs.size(); ++i)
      result.append(readResult(job.get(), i, outputs[i], shots, bitZeroRight));
  }
  return result;
}

// Members are destroyed in reverse order. Free all jobs before their session.
struct Submission {
  std::shared_ptr<Device> device;
  std::vector<JobResults> jobs;
  std::size_t shots;
  bool bitZeroRight;

  sample_result get() const { return collect(jobs, shots, bitZeroRight); }

  std::future<sample_result> localFuture() && {
    return std::async(std::launch::deferred, [submission = std::move(*this)] {
      return submission.get();
    });
  }

  detail::future future(ExecutionContextType type) && {
    std::vector<detail::future::Job> ids;
    std::map<std::string, std::string> config{
        {"schema", "2"},
        {"device", device->id},
        {"shots", std::to_string(shots)},
        {"result_order", bitZeroRight ? "bit0-right" : "bit0-left"}};
    for (const auto &[job, outputs] : jobs) {
      auto id = query<std::string>(
          [&](std::size_t n, void *p, std::size_t *size) {
            return QDMI_job_query_property(job.get(), QDMI_JOB_PROPERTY_ID, n,
                                           p, size);
          },
          "Reading QDMI job ID");
      if (!id || id->empty())
        return detail::future(std::move(*this).localFuture());
      ids.emplace_back(*id, outputs.front().name);
      config["readout." + *id] = nlohmann::json(outputs).dump();
    }
    return detail::future(std::move(*this).localFuture(), std::move(ids),
                          "qdmi", std::move(config), type);
  }
};

class QDMIJobResultRetriever final : public detail::JobResultRetriever {
public:
  sample_result retrieve(const std::vector<detail::future::Job> &jobs,
                         const std::map<std::string, std::string> &config,
                         ExecutionContextType type) override {
    const auto &id = config.at("device");
    const auto *target = get_platform().get_runtime_target();
    if (target &&
        (target->name != "qdmi" || target->runtimeConfig.at("device") != id))
      throw std::runtime_error("Select the persisted QDMI device '" + id +
                               "'.");
    const auto &schema = config.at("schema");
    if (schema != "1" && schema != "2")
      throw std::runtime_error("Unsupported persisted QDMI job schema.");
    const auto order = config.find("result_order");
    if (order != config.end() && order->second != "bit0-right" &&
        order->second != "bit0-left")
      throw std::runtime_error("Invalid persisted QDMI result order.");
    bool reverse = order == config.end() || order->second == "bit0-right";
    Submission pending{std::make_shared<Device>(id), {}, 0, reverse};
    if (schema == "2")
      pending.shots = std::stoull(config.at("shots"));
    for (const auto &[jobId, name] : jobs) {
      QDMI_Job raw = nullptr;
      auto status = QDMI_session_retrieve_job_by_id(pending.device->handle,
                                                    jobId.c_str(), &raw);
      Job job(raw, QDMI_job_free);
      if (status == QDMI_ERROR_NOTSUPPORTED)
        throw std::runtime_error(
            "QDMI device does not support reopening jobs.");
      check(status, "Reopening QDMI job '" + jobId + "'");
      std::vector<Readout> outputs;
      if (schema == "2") {
        outputs = nlohmann::json::parse(config.at("readout." + jobId))
                      .get<std::vector<Readout>>();
      } else {
        // Single-program futures written before QDMI introduced indexed
        // results.
        KernelExecution code;
        code.name = name;
        code.output_names = cudaq_json(
            nlohmann::json::parse(config.at("output_names." + jobId)));
        code.mapping_reorder_idx =
            nlohmann::json::parse(config.at("reorderIdx." + jobId))
                .get<std::vector<std::size_t>>();
        auto readout = readoutFor(code, type);
        readout.legacyCompactOrder = std::move(code.mapping_reorder_idx);
        outputs.push_back(std::move(readout));
        check(QDMI_job_query_property(raw, QDMI_JOB_PROPERTY_SHOTSNUM,
                                      sizeof(pending.shots), &pending.shots,
                                      nullptr),
              "Reading persisted QDMI job shot count");
        if (order == config.end()) {
          if (target && target->runtimeConfig.contains("result_order")) {
            pending.bitZeroRight =
                target->runtimeConfig.at("result_order") == "bit0-right";
          } else {
            QDMI_Program_Format format;
            check(QDMI_job_query_property(raw, QDMI_JOB_PROPERTY_PROGRAMFORMAT,
                                          sizeof(format), &format, nullptr),
                  "Reading legacy QDMI result order (select result_order if "
                  "unavailable)");
            pending.bitZeroRight = format == QDMI_PROGRAM_FORMAT_QASM2 ||
                                   format == QDMI_PROGRAM_FORMAT_QASM3;
          }
        }
      }
      pending.jobs.push_back({std::move(job), std::move(outputs)});
    }
    return pending.get();
  }
};

} // namespace

class QDMIState {
public:
  std::shared_ptr<Device> device;
  CompileTarget target;
  std::optional<QDMI_Program_Format> format;
  std::array<std::optional<std::string>, 5> jobParameters;
  bool bitZeroRight;

  QDMIState(std::string id, config::TargetConfig config,
            std::optional<QDMI_Program_Format> format, bool reverse)
      : device(std::make_shared<Device>(std::move(id))),
        target(CompileTarget::createFromConfig(std::move(config), {})),
        format(format), bitZeroRight(reverse) {
    target.supportConditionalsOnMeasureResults = false;
    target.supportExplicitMeasurements = false;
    target.supportObservableMeasurements = false;
    target.supportSampleWithoutMeasurements = false;
    target.replaceStateWithKernel = true;
    target.overrideAOTCompilation = true;
  }

  Submission submit(const CompiledModule &module, ExecutionContextType type,
                    std::size_t shots) const {
    const auto codes =
        cudaq_internal::compiler::CompiledModuleHelper::toKernelExecutions(
            module);
    Submission pending{device, {}, shots, bitZeroRight};
    if (codes.empty())
      return pending;

    std::vector<const MQT_CORE_QDMI_Compiled_Program_v1 *> programs;
    programs.reserve(codes.size());
    llvm::scope_exit freePrograms([&] {
      for (auto *program : programs)
        MQT_CORE_QDMI_free_compiled_program_v1(program);
    });
    std::vector<Readout> outputs;
    for (const auto &code : codes) {
      auto &raw = programs.emplace_back(nullptr);
      auto status = MQT_CORE_QDMI_compile_openqasm_v1(
          device->handle, code.code.size(), code.code.data(),
          format ? &*format : nullptr, &raw);
      if (status != QDMI_SUCCESS && raw && raw->error)
        throw std::runtime_error(raw->error);
      check(status, "Compiling a QDMI program");
      auto output = readoutFor(code, type);
      output.rawWidth = raw->rawWidth;
      if (raw->rawBits) {
        if (output.slots.empty()) {
          output.slots.assign(raw->rawBits, raw->rawBits + raw->width);
        } else {
          const std::span slots(raw->rawBits, raw->width);
          for (auto &slot : output.slots) {
            if (slot >= slots.size())
              throw std::runtime_error("Invalid CUDA-Q measurement slot.");
            slot = slots[slot];
          }
        }
      }
      outputs.push_back(std::move(output));
    }
    std::array<MQT_CORE_QDMI_Bytes_v1, 5> custom{};
    for (std::size_t i = 0; i < custom.size(); ++i)
      if (const auto &value = jobParameters[i])
        custom[i] = {value->c_str(), value->size() + 1};
    std::vector<QDMI_Job> handles(programs.size());
    std::size_t count = 0;
    pending.jobs.reserve(handles.size());
    check(MQT_CORE_QDMI_prepare_compiled_jobs_v1(
              device->handle, programs.size(), programs.data(), &shots,
              custom.data(), handles.data(), &count),
          "Preparing QDMI jobs");
    for (auto job : std::span(handles).first(count))
      pending.jobs.push_back({Job(job, QDMI_job_free), {}});
    if (count == 1)
      pending.jobs.front().outputs = std::move(outputs);
    else
      for (std::size_t i = 0; i < count; ++i)
        pending.jobs[i].outputs.push_back(std::move(outputs[i]));

    for (std::size_t i = 0; i < pending.jobs.size(); ++i) {
      auto status = QDMI_job_submit(pending.jobs[i].job.get());
      if (status < QDMI_SUCCESS) {
        for (const auto &submitted : std::span(pending.jobs).first(i))
          QDMI_job_cancel(submitted.job.get());
        check(status, "Submitting QDMI job");
      }
    }

    return pending;
  }
};

QDMIQPU::QDMIQPU() = default;
QDMIQPU::~QDMIQPU() = default;

void QDMIQPU::enqueue(QuantumTask &task) { execution_queue->enqueue(task); }
void QDMIQPU::setShots(int shots) { nShots = shots > 0 ? shots : 1000; }
void QDMIQPU::clearShots() { nShots = 1000; }
void QDMIQPU::setNoiseModel(const noise_model *model) {
  if (model)
    throw std::runtime_error(
        "Noise modeling is not supported by the QDMI backend.");
}

void QDMIQPU::setTargetBackend(const std::string &backend) {
  if (detail::getBackendConfigOption(backend, "emulate") == "true")
    throw std::runtime_error("QDMI does not support CUDA-Q emulation mode.");
  auto id = detail::getBackendConfigOption(backend, "device");
  if (!id || id->empty())
    throw std::runtime_error("A stable QDMI device ID is required.");
  auto format =
      requestedFormat(detail::getBackendConfigOption(backend, "program_format")
                          .value_or("auto"));
  auto order = detail::getBackendConfigOption(backend, "result_order")
                   .value_or("bit0-right");
  if (order != "bit0-right" && order != "bit0-left")
    throw std::runtime_error(
        "Expected QDMI result_order bit0-right or bit0-left.");
  auto configured = std::make_unique<QDMIState>(
      *id, detail::resolveTargetConfig(backend).config, format,
      order == "bit0-right");
  for (std::size_t i = 0; i < configured->jobParameters.size(); ++i)
    configured->jobParameters[i] = detail::getBackendConfigOption(
        backend, "job_custom" + std::to_string(i + 1));
  state = std::move(configured);
  detail::registerPlatformCleanup();
  CUDAQ_INFO("Opened QDMI device '{}'.", *id);
}

CompileTarget QDMIQPU::getCompileTarget(const RuntimeTarget *) {
  if (!state)
    throw std::runtime_error("QDMI QPU is not configured.");
  return state->target;
}

async_sample_result QDMIQPU::launchKernel(const async_sample_policy &policy,
                                          const CompiledModule &module,
                                          KernelArgs) {
  auto shots = policy.inner.options.shots;
  return async_sample_result(
      state
          ->submit(module, ExecutionContextType::sample, shots ? shots : nShots)
          .future(ExecutionContextType::sample));
}

async_observe_result QDMIQPU::launchKernel(const async_observe_policy &policy,
                                           const CompiledModule &module,
                                           KernelArgs) {
  auto shots = policy.inner.options.shots;
  return async_observe_result(state
                                  ->submit(module,
                                           ExecutionContextType::observe,
                                           shots > 0 ? shots : nShots)
                                  .future(ExecutionContextType::observe),
                              &policy.inner.spin);
}

sample_result QDMIQPU::launchKernel(const sample_policy &policy,
                                    const CompiledModule &module,
                                    KernelArgs args) {
  auto shots = policy.options.shots;
  return state
      ->submit(module, ExecutionContextType::sample, shots ? shots : nShots)
      .get();
}

observe_result QDMIQPU::launchKernel(const observe_policy &policy,
                                     const CompiledModule &module,
                                     KernelArgs args) {
  auto shots = policy.options.shots;
  auto pending = state->submit(module, ExecutionContextType::observe,
                               shots > 0 ? shots : nShots);
  return async_observe_result(std::move(pending).localFuture(), &policy.spin)
      .get();
}

} // namespace cudaq

CUDAQ_REGISTER_TYPE(cudaq::QPU, cudaq::QDMIQPU, qdmi)
static cudaq::detail::JobResultRetriever::RegistryType::Add<
    cudaq::QDMIJobResultRetriever>
    qdmiJobResultRetrieverRegistration("qdmi");
