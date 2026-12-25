#include <thread>

namespace minicomm_cage_test {
int forbidden_thread() {
  std::thread t([]() {});
  t.join();
  return 0;
}
}  // namespace minicomm_cage_test
