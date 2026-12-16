/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// clang-format on

#include <cudaq.h>

__qpu__ void nullary_test(cudaq::EntryPoint<int> &self) {
  unsigned result = 0;
  cudaq::qvector v(8);
  h(v);
  z(v);
  for (int i = 0; i < 8; i++) {
    bool w = mz(v[i]);
    result |= ((unsigned)w) << (8 - 1 - i);
  }
  self.log_output(result);
}

__qpu__ void unary_test(cudaq::EntryPoint<int> &self, int count) {
  unsigned result = 0;
  cudaq::qvector v(count);
  h(v);
  z(v);
  for (int i = 0; i < count; i++) {
    bool w = mz(v[i]);
    result |= ((unsigned)w) << (count - 1 - i);
  }
  self.log_output(result);
}

__qpu__ void vector_bool_test(cudaq::EntryPoint<std::vector<bool>> &self) {
  std::vector<bool> vec{true, false};
  self.log_output(vec);
}

__qpu__ void mz_test(cudaq::EntryPoint<bool> &self) {
  cudaq::qubit q;
  h(q);
  self.log_output(static_cast<bool>(mz(q)));
}

struct vector_mz_test : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(5);
    cudaq::qubit p;
    x(q);
    log_output(cudaq::to_bools(mz(q)));
  }
};

__qpu__ void vector_int_test(cudaq::EntryPoint<std::vector<int>> &self) {
  std::vector<int> result(2);
  result[0] = 42;
  result[1] = -13;
  self.log_output(result);
}

__qpu__ void vector_float_test(cudaq::EntryPoint<std::vector<float>> &self) {
  std::vector<float> result(3);
  result[0] = 3.141592653589;
  result[1] = 2.718281828459;
  result[2] = 6.62607015;
  self.log_output(result);
}

/// TODO: this currently fails due to a missing support for tuple copy
// constructor in ConvertExpr.cpp
// __qpu__ std::tuple<int, bool> tuple_test(std::tuple<int, bool> tup) {
//   cudaq::qvector v(2);
//   return tup;
// }

struct MyTuple {
  bool boolVal;
  std::int64_t i64Val;
  double f64Val;
};

// A struct output takes a call of `log_output` for each member, in order.
auto struct_test = cudaq::make_entry_point<MyTuple>(
    [](cudaq::EntryPoint<MyTuple> &self) __qpu__ {
      self.log_output(true);
      self.log_output(static_cast<std::int64_t>(654));
      self.log_output(9.123);
    });

int main() {
  std::size_t shots = 10;
  int c = 0;
  {
    const auto results =
        cudaq::launch(cudaq::policy::run<int>{shots},
                      cudaq::make_entry_point<int>(nullary_test));
    if (results.size() != shots) {
      printf("FAILED! Expected %lu shots. Got %lu\n", shots, results.size());
    } else {
      for (auto i : results)
        printf("%d: %d\n", c++, i);
      printf("success - nullary_test\n");
    }
  }

  {
    const auto results =
        cudaq::launch(cudaq::policy::run<int>{shots},
                      cudaq::make_entry_point<int>(unary_test), 4);
    c = 0;
    if (results.size() != shots) {
      printf("FAILED! Expected %lu shots. Got %lu\n", shots, results.size());
    } else {
      for (auto i : results)
        printf("%d: %d\n", c++, i);
      printf("success - unary_test\n");
    }
  }

  // TODO: this currently fails due to a missing support for tuple copy
  // constructor in ConvertExpr.cpp
  // {
  //   std::tuple<int, bool> t{13, true};
  //   const auto results = cudaq::run(50, unary_test_tuple, t);
  //   int c = 0;
  //   if (results.size() != 50) {
  //     printf("unary_test_list FAILED! Expected 50 shots. Got %lu\n",
  //     results.size());
  //   } else {
  //     printf("Got %lu\n", results.size());
  //     for (auto i : results) {
  //       printf("%d: [", c++);
  //       auto [a,b] = i;
  //       printf("%d, %d", a, b);
  //       printf("]\n");
  //     }
  //     printf("success!\n");
  //   }
  // }

  // Run async
  {
    const auto results =
        cudaq::launch_async(cudaq::policy::run<int>{shots}.on_qpu(/*qpu_id=*/0),
                            cudaq::make_entry_point<int>(nullary_test))
            .get();
    if (results.size() != shots) {
      printf("FAILED! Expected %lu shots. Got %lu\n", shots, results.size());
    } else {
      for (auto i : results)
        printf("%d: %d\n", c++, i);
      printf("success async - nullary_test\n");
    }
  }

  {
    const auto results =
        cudaq::launch_async(cudaq::policy::run<int>{shots}.on_qpu(/*qpu_id=*/0),
                            cudaq::make_entry_point<int>(unary_test), 4)
            .get();
    c = 0;
    if (results.size() != shots) {
      printf("FAILED! Expected %lu shots. Got %lu\n", shots, results.size());
    } else {
      for (auto i : results)
        printf("%d: %d\n", c++, i);
      printf("success async - unary_test\n");
    }
  }

  shots = 5;
  {
    const std::vector<std::vector<bool>> results = cudaq::launch(
        cudaq::policy::run<std::vector<bool>>{shots},
        cudaq::make_entry_point<std::vector<bool>>(vector_bool_test));
    c = 0;
    if (results.size() != shots) {
      printf("FAILED! Expected %lu shots. Got %lu\n", shots, results.size());
    } else {
      for (auto i : results) {
        printf("%d: {%d , %d}\n", c++, (bool)i[0], (bool)i[1]);
        assert(i[0] == true);
        assert(i[1] == false);
      }
      printf("success - vector_bool_test\n");
    }
  }

  {
    const std::vector<bool> results =
        cudaq::launch(cudaq::policy::run<bool>{shots},
                      cudaq::make_entry_point<bool>(mz_test));
    c = 0;
    if (results.size() != shots) {
      printf("FAILED! Expected %lu shots. Got %lu\n", shots, results.size());
    } else {
      for (auto i : results)
        printf("%d: %d\n", c++, (bool)i);
      printf("success - mz_test\n");
    }
  }

  {
    const std::vector<std::vector<bool>> results = cudaq::launch(
        cudaq::policy::run<std::vector<bool>>{shots}, vector_mz_test{});
    c = 0;
    if (results.size() != shots) {
      printf("FAILED! Expected %lu shots. Got %lu\n", shots, results.size());
    } else {
      for (auto i : results) {
        printf("%d: {", c++);
        for (auto b : i)
          printf("%d ", (bool)b);
        printf("}\n");
      }
      printf("success - vector_mz_test\n");
    }
  }

  {
    const std::vector<std::vector<int>> results = cudaq::launch(
        cudaq::policy::run<std::vector<int>>{shots},
        cudaq::make_entry_point<std::vector<int>>(vector_int_test));
    c = 0;
    if (results.size() != shots) {
      printf("FAILED! Expected %lu shots. Got %lu\n", shots, results.size());
    } else {
      for (auto i : results) {
        printf("%d: {%d , %d}\n", c++, i[0], i[1]);
        assert(i[0] == 42);
        assert(i[1] == -13);
      }
      printf("success - vector_int_test\n");
    }
  }

  {
    const std::vector<std::vector<float>> results = cudaq::launch(
        cudaq::policy::run<std::vector<float>>{shots},
        cudaq::make_entry_point<std::vector<float>>(vector_float_test));
    c = 0;
    if (results.size() != shots) {
      printf("FAILED! Expected %lu shots. Got %lu\n", shots, results.size());
    } else {
      for (auto i : results)
        printf("%d: {%f , %f , %f}\n", c++, i[0], i[1], i[2]);
      printf("success - vector_float_test\n");
    }
  }

  {
    const auto results =
        cudaq::launch(cudaq::policy::run<MyTuple>{shots}, struct_test);
    if (results.size() != shots) {
      printf("FAILED! Expected %lu shots. Got %lu\n", shots, results.size());
    } else {
      c = 0;
      for (auto i : results)
        printf("%d: {%s, %lld, %f}\n", c++, i.boolVal ? "true" : "false",
               static_cast<long long>(i.i64Val), i.f64Val);
      printf("success - struct_test\n");
    }
  }

  return 0;
}

// CHECK: success - nullary_test
// CHECK: success - unary_test
// CHECK: success async - nullary_test
// CHECK: success async - unary_test
// CHECK: success - vector_bool_test
// CHECK: success - mz_test
// CHECK: success - vector_mz_test
// CHECK: success - vector_int_test
// CHECK: success - vector_float_test
// CHECK: success - struct_test
