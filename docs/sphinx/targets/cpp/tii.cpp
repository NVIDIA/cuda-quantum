//
// Available projects and devices are show in the dashboard:
// https://q-cloud.tii.ae/projects/
//
// The authentication key must be stored (or exported) as environment variable:
// ```
// export TII_API_TOKEN="your-tii-token"
// ```
//
// Compile and run with:
// ```
// nvq++ --target tii --tii-device tii-sim \
// --tii-project <tii-project-name> tii.cpp
// ./a.out
// ```

#include <cudaq.h>
#include <fstream>

struct bell_state : cudaq::EntryPoint<std::vector<bool>> {
  auto operator()() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    log_output(cudaq::to_bools(mz(q)));
  }
};

int main() {
  // Increase shots count for better distribution of results.
  // Using small number here for testing purposes.
  constexpr std::size_t SHOTS = 50;
  // Submit to `tii` synchronously.
  auto result_counts = cudaq::sample(SHOTS, bell_state{});
  result_counts.dump();
}
