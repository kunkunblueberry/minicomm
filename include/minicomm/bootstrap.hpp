#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace minicomm {

inline constexpr int kMaxRanks = 8;
inline constexpr int kMaxFdsPerRank = 16;

class Bootstrap {
 public:
  Bootstrap() noexcept;
  ~Bootstrap() noexcept;

  Bootstrap(const Bootstrap&) = delete;
  Bootstrap& operator=(const Bootstrap&) = delete;
  Bootstrap(Bootstrap&&) = delete;
  Bootstrap& operator=(Bootstrap&&) = delete;

  void init(int rank, int world_size, const std::string& uds_path, int timeout_ms = 10000);
  void close() noexcept;

  void allgather(const void* send_buf, void* recv_buf, std::size_t bytes_per_rank);
  void allgather_fds(const int* send_fds, int num_fds, int* recv_fds);
  void barrier();

  bool is_open() const noexcept { return open_; }
  int rank() const noexcept { return rank_; }
  int world_size() const noexcept { return world_size_; }

 private:
  int rank_ = -1;
  int world_size_ = 0;
  int timeout_ms_ = 10000;
  int listen_fd_ = -1;
  int peer_fds_[kMaxRanks];
  std::string uds_path_;
  std::uint64_t uds_dev_ = 0;
  std::uint64_t uds_ino_ = 0;
  bool owns_uds_path_ = false;
  bool open_ = false;
};

}  // namespace minicomm
