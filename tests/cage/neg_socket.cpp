#include <sys/socket.h>

namespace minicomm_cage_test {
int forbidden_socket() {
  return ::socket(AF_UNIX, SOCK_STREAM, 0);
}
}  // namespace minicomm_cage_test
