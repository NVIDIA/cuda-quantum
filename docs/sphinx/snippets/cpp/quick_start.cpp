/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Compile and run with: `nvq++ quick_start.cpp && ./a.out`
// [Begin Documentation]
#include <cudaq.h>

__qpu__ void kernel(cudaq::EntryPoint<std::vector<bool>> &self,
                    int qubit_count) {
  cudaq::qvector qubits(qubit_count);
  h(qubits[0]);
  for (auto i = 1; i < qubit_count; ++i) {
    cx(qubits[0], qubits[i]);
  }
  self.log_output(cudaq::to_bools(mz(qubits)));
}

int main(int argc, char *argv[]) {
  auto qubit_count = 1 < argc ? atoi(argv[1]) : 2;
  auto result = cudaq::sample(
      cudaq::make_entry_point<std::vector<bool>>(kernel), qubit_count);
  result.dump(); // Example: { 11:500 00:500 }
}
// [End Documentation]
