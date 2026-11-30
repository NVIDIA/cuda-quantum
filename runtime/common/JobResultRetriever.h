/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "Future.h"
#include "Registry.h"

namespace cudaq::detail {

/// Provider-neutral extension point for reopening serialized asynchronous
/// jobs that are not served through the CUDA-Q REST helper interface.
class JobResultRetriever : public registry::RegisteredType<JobResultRetriever> {
public:
  virtual ~JobResultRetriever() = default;
  virtual sample_result
  retrieve(const std::vector<future::Job> &jobs,
           const std::map<std::string, std::string> &config,
           ExecutionContextType resultType) = 0;
};

} // namespace cudaq::detail
