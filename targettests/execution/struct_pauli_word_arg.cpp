/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: nvq++ %s -o %t && %t | FileCheck %s

#include <cmath>
#include <cudaq.h>

// A struct argument with a `cudaq::pauli_word` member, at different offsets.

struct Middle {
  int a;
  cudaq::pauli_word w;
  int b;
};

struct First {
  cudaq::pauli_word w;
  int b;
};

struct Last {
  char a;
  cudaq::pauli_word w;
};

// exp(i pi/2 P) flips the qubits where the word has an X.
struct sample_middle : cudaq::EntryPoint<std::vector<bool>> {
  void operator()(Middle p) __qpu__ {
    cudaq::qvector q(3);
    exp_pauli(M_PI_2, q, p.w);
    bool b0 = mz(q[0]);
    bool b1 = mz(q[1]);
    bool b2 = mz(q[2]);
    std::vector<bool> bits = {b0, b1, b2};
    log_output(bits);
  }
};

struct run_middle : cudaq::EntryPoint<int> {
  void operator()(Middle p) __qpu__ {
    cudaq::qvector q(3);
    exp_pauli(M_PI_2, q, p.w);
    int bits = 0;
    for (int i = 0; i < 3; i++)
      if (mz(q[i]))
        bits = bits + (1 << i);
    log_output(p.a * 100 + p.b * 10 + bits);
  }
};

struct run_first : cudaq::EntryPoint<int> {
  void operator()(First p) __qpu__ {
    cudaq::qvector q(3);
    exp_pauli(M_PI_2, q, p.w);
    int bits = 0;
    for (int i = 0; i < 3; i++)
      if (mz(q[i]))
        bits = bits + (1 << i);
    log_output(p.b * 10 + bits);
  }
};

struct run_last : cudaq::EntryPoint<int> {
  void operator()(Last p) __qpu__ {
    cudaq::qvector q(3);
    exp_pauli(M_PI_2, q, p.w);
    int bits = 0;
    for (int i = 0; i < 3; i++)
      if (mz(q[i]))
        bits = bits + (1 << i);
    log_output(p.a * 10 + bits);
  }
};

struct run_vector : cudaq::EntryPoint<int> {
  void operator()(std::vector<Middle> ps) __qpu__ {
    cudaq::qvector q(3);
    int sum = 0;
    for (std::size_t i = 0; i < ps.size(); i++) {
      exp_pauli(M_PI_2, q, ps[i].w);
      sum = sum + ps[i].a * 100 + ps[i].b * 10;
    }
    int bits = 0;
    for (int i = 0; i < 3; i++)
      if (mz(q[i]))
        bits = bits + (1 << i);
    log_output(sum + bits);
  }
};

int main() {
  Middle m{3, cudaq::pauli_word{"XIX"}, 7};

  sample_middle{}(m);
  printf("direct call done\n");

  auto counts = cudaq::sample(sample_middle{}, m);
  printf("sample: %s %zu\n", counts.most_probable().c_str(), counts.size());

  printf("middle: %d\n",
         cudaq::launch(cudaq::policy::run<int>{1}, run_middle{}, m)[0]);

  First f{cudaq::pauli_word{"IXI"}, 4};
  printf("first: %d\n",
         cudaq::launch(cudaq::policy::run<int>{1}, run_first{}, f)[0]);

  Last l{2, cudaq::pauli_word{"IIX"}};
  printf("last: %d\n",
         cudaq::launch(cudaq::policy::run<int>{1}, run_last{}, l)[0]);

  std::vector<Middle> v{{1, cudaq::pauli_word{"XII"}, 2},
                        {3, cudaq::pauli_word{"IIX"}, 4}};
  printf("vector: %d\n",
         cudaq::launch(cudaq::policy::run<int>{1}, run_vector{}, v)[0]);
  return 0;
}

// CHECK: direct call done
// CHECK: sample: 101 1
// CHECK: middle: 375
// CHECK: first: 42
// CHECK: last: 24
// CHECK: vector: 465
