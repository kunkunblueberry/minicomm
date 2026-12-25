#include "minicomm/resources.hpp"

#include <cstddef>

namespace minicomm_cage_test {
std::size_t clean_peer_buffer_bytes(const minicomm::PeerBufferView& v) noexcept {
  return v.bytes;
}
}  // namespace minicomm_cage_test
