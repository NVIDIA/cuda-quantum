/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates and Contributors. *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// Simulators
// RUN: nvq++ %s -o %t && %t | FileCheck %s

// Quantum emulators
// RUN: if %infleqtion_avail; then nvq++ --target infleqtion --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %ionq_avail; then nvq++ --target ionq       --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %iqm_avail; then nvq++ --target iqm        --emulate %s -o %t && IQM_QPU_QA=%iqm_tests_dir/Crystal_5.txt  %t | FileCheck %s; fi
// RUN: if %oqc_avail; then nvq++ --target oqc        --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %braket_avail; then nvq++ --target braket --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %quantum_machines_avail; then nvq++ --target quantum_machines --quantum_machines-qubit_mapping_mode backend --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

#include <cudaq.h>
#include <iostream>

__qpu__ float test_const_prop_cast() { return M_SQRT1_2; }

__qpu__ void test_const_prop_cast_caller() {
  auto c = test_const_prop_cast();
  cudaq::qvector v(std::vector<cudaq::complex>({c, c, 0., 0.}));
}

__qpu__ void test_complex_constant_array() {
  cudaq::qvector v(std::vector<cudaq::complex>({M_SQRT1_2, M_SQRT1_2, 0., 0.}));
}

__qpu__ void test_complex_constant_array_floating_point() {
  cudaq::qvector v(
      std::vector<std::complex<cudaq::real>>({M_SQRT1_2, M_SQRT1_2, 0., 0.}));
}

__qpu__ void
test_complex_constant_array2(cudaq::EntryPoint<std::vector<bool>> &self) {
  cudaq::qvector v(std::vector<cudaq::complex>{M_SQRT1_2, M_SQRT1_2, 0., 0., 0.,
                                               0., M_SQRT1_2, M_SQRT1_2});
  self.log_output(cudaq::to_bools(mz(v)));
}

__qpu__ void test_complex_constant_array3() {
  cudaq::qvector v({cudaq::complex(M_SQRT1_2), cudaq::complex(M_SQRT1_2),
                    cudaq::complex(0.0), cudaq::complex(0.0)});
}

__qpu__ void
test_complex_array_param(cudaq::EntryPoint<std::vector<bool>> &self,
                         std::vector<cudaq::complex> inState) {
  cudaq::qvector q1{inState};
  self.log_output(cudaq::to_bools(mz(q1)));
}

__qpu__ void test_complex_array_param_floating_point(
    cudaq::EntryPoint<std::vector<bool>> &self,
    std::vector<std::complex<cudaq::real>> inState) {
  cudaq::qvector q1{inState};
  self.log_output(cudaq::to_bools(mz(q1)));
}

__qpu__ void
test_real_constant_array(cudaq::EntryPoint<std::vector<bool>> &self) {
  cudaq::qvector v({M_SQRT1_2, M_SQRT1_2, 0., 0.});
  self.log_output(cudaq::to_bools(mz(v)));
}

__qpu__ void test_real_constant_array_floating_point() {
  cudaq::qvector v(std::vector<cudaq::real>({M_SQRT1_2, M_SQRT1_2, 0., 0.}));
}

__qpu__ void test_real_array_param(cudaq::EntryPoint<std::vector<bool>> &self,
                                   std::vector<cudaq::real> inState) {
  cudaq::qvector q1{inState};
  self.log_output(cudaq::to_bools(mz(q1)));
}

__qpu__ void
test_real_array_param_floating_point(cudaq::EntryPoint<std::vector<bool>> &self,
                                     std::vector<cudaq::real> inState) {
  cudaq::qvector q1{inState};
  self.log_output(cudaq::to_bools(mz(q1)));
}

__qpu__ void test_negative_amplitudes() {
  cudaq::qvector v(
      std::vector<std::complex<cudaq::real>>({M_SQRT1_2, -M_SQRT1_2}));
  h(v); // this would result in |1> state
}

void printCounts(cudaq::sample_result &result) {
  std::vector<std::string> values{};
  for (auto &&[bits, counts] : result)
    values.push_back(bits);

  std::sort(values.begin(), values.end());
  for (auto &&bits : values)
    std::cout << bits << '\n';
}

int main() {
  {
    auto counts = cudaq::sample(test_const_prop_cast_caller);
    printCounts(counts);
  }

  // CHECK: 00
  // CHECK: 10

  {
    auto counts = cudaq::sample(test_complex_constant_array);
    printCounts(counts);
  }

  // CHECK: 00
  // CHECK: 10

  {
    auto counts = cudaq::sample(test_complex_constant_array_floating_point);
    printCounts(counts);
  }

  // CHECK: 00
  // CHECK: 10

  {
    std::cout << "test4\n";
    auto counts = cudaq::sample(cudaq::make_entry_point<std::vector<bool>>(
        test_complex_constant_array2));
    printCounts(counts);
  }

  // CHECK-LABEL: test4
  // CHECK: 000
  // CHECK: 011
  // CHECK: 100
  // CHECK: 111

  {
    auto counts = cudaq::sample(test_complex_constant_array3);
    printCounts(counts);
  }

  // CHECK: 00
  // CHECK: 10

  {
    auto counts = cudaq::sample(
        cudaq::make_entry_point<std::vector<bool>>(test_real_constant_array));
    printCounts(counts);
  }

  // CHECK: 00
  // CHECK: 10

  {
    auto counts = cudaq::sample(test_real_constant_array_floating_point);
    printCounts(counts);
  }

  // CHECK: 00
  // CHECK: 10

  {
    std::vector<cudaq::complex> vec{M_SQRT1_2, M_SQRT1_2, 0., 0.};
    std::vector<cudaq::complex> vec1{0., 0., M_SQRT1_2, M_SQRT1_2};
    {
      // Passing state data as argument (kernel mode)
      auto counts = cudaq::sample(
          cudaq::make_entry_point<std::vector<bool>>(test_complex_array_param),
          vec);
      printCounts(counts);

      // CHECK: 00
      // CHECK: 10

      counts = cudaq::sample(
          cudaq::make_entry_point<std::vector<bool>>(test_complex_array_param),
          vec1);
      printCounts(counts);

      // CHECK: 01
      // CHECK: 11
    }
    {
      // Passing state data as argument (kernel mode)
      auto counts = cudaq::sample(cudaq::make_entry_point<std::vector<bool>>(
                                      test_complex_array_param_floating_point),
                                  vec);
      printCounts(counts);

      // CHECK: 00
      // CHECK: 10

      counts = cudaq::sample(cudaq::make_entry_point<std::vector<bool>>(
                                 test_complex_array_param_floating_point),
                             vec1);
      printCounts(counts);

      // CHECK: 01
      // CHECK: 11
    }

    {
      // Passing state data as argument (builder mode)
      auto [kernel, v] = cudaq::make_kernel<std::vector<cudaq::complex>>();
      auto qubits = kernel.qalloc(v);

      auto counts = cudaq::sample(kernel, vec);
      printCounts(counts);

      // CHECK: 00
      // CHECK: 10

      counts = cudaq::sample(kernel, vec1);
      printCounts(counts);

      // CHECK: 01
      // CHECK: 11
    }
  }

  {
    std::vector<cudaq::real> vec{M_SQRT1_2, M_SQRT1_2, 0., 0.};
    std::vector<cudaq::real> vec1{0., 0., M_SQRT1_2, M_SQRT1_2};
    {
      // Passing state data as argument (kernel mode)
      auto counts = cudaq::sample(
          cudaq::make_entry_point<std::vector<bool>>(test_real_array_param),
          vec);
      printCounts(counts);

      // CHECK: 00
      // CHECK: 10

      counts = cudaq::sample(
          cudaq::make_entry_point<std::vector<bool>>(test_real_array_param),
          vec1);
      printCounts(counts);

      // CHECK: 01
      // CHECK: 11
    }
    {
      // Passing state data as argument (kernel mode)
      auto counts = cudaq::sample(cudaq::make_entry_point<std::vector<bool>>(
                                      test_real_array_param_floating_point),
                                  vec);
      printCounts(counts);

      // CHECK: 00
      // CHECK: 10

      counts = cudaq::sample(cudaq::make_entry_point<std::vector<bool>>(
                                 test_real_array_param_floating_point),
                             vec1);
      printCounts(counts);

      // CHECK: 01
      // CHECK: 11
    }

    {
      // Passing state data as argument (builder mode)
      auto [kernel, v] = cudaq::make_kernel<std::vector<cudaq::real>>();
      auto qubits = kernel.qalloc(v);

      auto counts = cudaq::sample(kernel, vec);
      printCounts(counts);

      // CHECK: 00
      // CHECK: 10

      counts = cudaq::sample(kernel, vec1);
      printCounts(counts);

      // CHECK: 01
      // CHECK: 11
    }
  }
  {
    auto counts = cudaq::sample(test_negative_amplitudes);
    printCounts(counts);

    // CHECK: 1
  }
}
