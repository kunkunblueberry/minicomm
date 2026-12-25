#include <mutex>

namespace minicomm_cage_test {
int forbidden_mutex() {
  std::mutex m;
  std::lock_guard<std::mutex> lk(m);
  return 0;
}
}  // namespace minicomm_cage_test
