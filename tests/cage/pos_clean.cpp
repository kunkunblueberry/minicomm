#include "minicomm/resources.hpp"

#include <cstddef>

namespace minicomm_cage_test {
std::size_t clean_peer_data_bytes(const minicomm::PeerTable& pt) noexcept {
  return pt.data_bytes;
}
}  // namespace minicomm_cage_test
