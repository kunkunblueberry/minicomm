#include "minicomm/bootstrap.hpp"

#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace minicomm {
namespace {

using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;

[[noreturn]] void fail_loud(const char* op, const char* detail, int err = 0) {
  if (err != 0) {
    std::fprintf(stderr, "[minicomm][bootstrap] FATAL %s: %s (errno=%d: %s)\n",
                 op, detail, err, std::strerror(err));
  } else {
    std::fprintf(stderr, "[minicomm][bootstrap] FATAL %s: %s\n", op, detail);
  }
  std::fflush(stderr);
  std::abort();
}

int remaining_ms(TimePoint deadline) {
  const auto now = Clock::now();
  if (now >= deadline) return 0;
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
  return static_cast<int>(std::min<long long>(ms, 0x7fffffffLL));
}

void wait_fd(int fd, short events, TimePoint deadline, const char* op) {
  for (;;) {
    const int rem = remaining_ms(deadline);
    if (rem <= 0) fail_loud(op, "timed out waiting on socket");
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = events;
    const int rc = ::poll(&pfd, 1, rem);
    if (rc < 0) {
      if (errno == EINTR) continue;
      fail_loud(op, "poll() failed", errno);
    }
    if (rc == 0) fail_loud(op, "poll() timed out");
    if (pfd.revents & POLLNVAL) fail_loud(op, "poll() reported POLLNVAL");
    if ((pfd.revents & (POLLERR | POLLHUP)) && !(pfd.revents & events)) {
      fail_loud(op, "peer disconnected (POLLERR/POLLHUP)");
    }
    return;
  }
}

void send_exact(int fd, const void* buf, std::size_t n, TimePoint deadline, const char* op) {
  const auto* p = static_cast<const unsigned char*>(buf);
  std::size_t sent = 0;
  while (sent < n) {
    wait_fd(fd, POLLOUT, deadline, op);
    const ssize_t rc = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
    if (rc < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      fail_loud(op, "send() failed", errno);
    }
    if (rc == 0) fail_loud(op, "send() returned 0 (peer closed)");
    sent += static_cast<std::size_t>(rc);
  }
}

void recv_exact(int fd, void* buf, std::size_t n, TimePoint deadline, const char* op) {
  auto* p = static_cast<unsigned char*>(buf);
  std::size_t got = 0;
  while (got < n) {
    wait_fd(fd, POLLIN, deadline, op);
    const ssize_t rc = ::recv(fd, p + got, n - got, MSG_DONTWAIT);
    if (rc < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      fail_loud(op, "recv() failed", errno);
    }
    if (rc == 0) fail_loud(op, "recv() EOF (peer disconnected)");
    got += static_cast<std::size_t>(rc);
  }
}

void send_fds_msg(int sock_fd, const int* fds, int count, TimePoint deadline) {
  constexpr int kMaxTotalFds = kMaxRanks * kMaxFdsPerRank;
  if (count <= 0 || count > kMaxTotalFds) {
    fail_loud("send_fds_msg", "fd count out of range");
  }

  std::int32_t payload = count;
  iovec iov{};
  iov.iov_base = &payload;
  iov.iov_len = sizeof(payload);

  alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * kMaxTotalFds)];
  std::memset(cbuf, 0, sizeof(cbuf));

  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = cbuf;
  msg.msg_controllen = CMSG_SPACE(sizeof(int) * static_cast<std::size_t>(count));

  cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
  cmsg->cmsg_level = SOL_SOCKET;
  cmsg->cmsg_type = SCM_RIGHTS;
  cmsg->cmsg_len = CMSG_LEN(sizeof(int) * static_cast<std::size_t>(count));
  std::memcpy(CMSG_DATA(cmsg), fds, sizeof(int) * static_cast<std::size_t>(count));

  for (;;) {
    wait_fd(sock_fd, POLLOUT, deadline, "send_fds_msg");
    const ssize_t rc = ::sendmsg(sock_fd, &msg, MSG_NOSIGNAL | MSG_DONTWAIT);
    if (rc < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      fail_loud("send_fds_msg", "sendmsg() failed", errno);
    }
    if (rc != static_cast<ssize_t>(sizeof(payload))) {
      fail_loud("send_fds_msg", "short sendmsg() payload");
    }
    return;
  }
}

void recv_fds_msg(int sock_fd, int* out_fds, int expected_count, TimePoint deadline) {
  constexpr int kMaxTotalFds = kMaxRanks * kMaxFdsPerRank;
  if (expected_count <= 0 || expected_count > kMaxTotalFds) {
    fail_loud("recv_fds_msg", "expected fd count out of range");
  }

  std::int32_t payload = 0;
  iovec iov{};
  iov.iov_base = &payload;
  iov.iov_len = sizeof(payload);

  alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * kMaxTotalFds)];
  std::memset(cbuf, 0, sizeof(cbuf));

  msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = cbuf;
  msg.msg_controllen = CMSG_SPACE(sizeof(int) * static_cast<std::size_t>(expected_count));

  ssize_t rc = 0;
  for (;;) {
    wait_fd(sock_fd, POLLIN, deadline, "recv_fds_msg");
    rc = ::recvmsg(sock_fd, &msg, MSG_DONTWAIT);
    if (rc < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      fail_loud("recv_fds_msg", "recvmsg() failed", errno);
    }
    break;
  }
  if (rc == 0) fail_loud("recv_fds_msg", "recvmsg() EOF (peer disconnected)");
  if (rc != static_cast<ssize_t>(sizeof(payload))) {
    fail_loud("recv_fds_msg", "short recvmsg() payload");
  }
  if (msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) {
    fail_loud("recv_fds_msg", "recvmsg() truncated control message");
  }
  if (payload != expected_count) {
    fail_loud("recv_fds_msg", "payload fd count mismatch");
  }

  int got = 0;
  for (cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
    if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
      const std::size_t data_len = cmsg->cmsg_len - CMSG_LEN(0);
      const int n = static_cast<int>(data_len / sizeof(int));
      if (got + n > expected_count) {
        for (int i = 0; i < got; ++i) ::close(out_fds[i]);
        fail_loud("recv_fds_msg", "received more fds than expected");
      }
      std::memcpy(out_fds + got, CMSG_DATA(cmsg), sizeof(int) * static_cast<std::size_t>(n));
      got += n;
    }
  }
  if (got != expected_count) {
    for (int i = 0; i < got; ++i) ::close(out_fds[i]);
    fail_loud("recv_fds_msg", "received fewer fds than expected");
  }
}

sockaddr_un make_addr(const std::string& path) {
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (path.empty() || path.size() >= sizeof(addr.sun_path)) {
    fail_loud("init", "uds_path empty or exceeds sun_path limit");
  }
  std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
  return addr;
}

}  // namespace

Bootstrap::Bootstrap() noexcept {
  for (int i = 0; i < kMaxRanks; ++i) peer_fds_[i] = -1;
}

Bootstrap::~Bootstrap() noexcept { close(); }

void Bootstrap::init(int rank, int world_size, const std::string& uds_path, int timeout_ms) {
  if (open_) fail_loud("init", "Bootstrap already initialized");
  if (world_size < 1 || world_size > kMaxRanks) {
    fail_loud("init", "world_size must be in [1, 8]");
  }
  if (rank < 0 || rank >= world_size) {
    fail_loud("init", "rank out of [0, world_size)");
  }
  if (timeout_ms <= 0) fail_loud("init", "timeout_ms must be > 0");

  rank_ = rank;
  world_size_ = world_size;
  timeout_ms_ = timeout_ms;
  uds_path_ = uds_path;

  if (world_size == 1) {
    open_ = true;
    return;
  }

  const sockaddr_un addr = make_addr(uds_path);
  const TimePoint deadline = Clock::now() + std::chrono::milliseconds(timeout_ms_);

  if (rank == 0) {
    listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (listen_fd_ < 0) fail_loud("init", "socket() failed", errno);
    if (::bind(listen_fd_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
      fail_loud("init", "bind() failed (uds_path already exists or invalid)", errno);
    }
    struct stat st{};
    if (::lstat(uds_path.c_str(), &st) != 0 || !S_ISSOCK(st.st_mode)) {
      fail_loud("init", "lstat() after bind failed", errno);
    }
    uds_dev_ = static_cast<std::uint64_t>(st.st_dev);
    uds_ino_ = static_cast<std::uint64_t>(st.st_ino);
    owns_uds_path_ = true;
    if (::listen(listen_fd_, kMaxRanks) != 0) {
      fail_loud("init", "listen() failed", errno);
    }

    const uid_t my_uid = ::geteuid();
    for (int i = 1; i < world_size; ++i) {
      wait_fd(listen_fd_, POLLIN, deadline, "accept");
      int fd = -1;
      for (;;) {
        fd = ::accept(listen_fd_, nullptr, nullptr);
        if (fd >= 0) break;
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          wait_fd(listen_fd_, POLLIN, deadline, "accept");
          continue;
        }
        fail_loud("init", "accept() failed", errno);
      }
      ucred cred{};
      socklen_t cred_len = sizeof(cred);
      if (::getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &cred_len) != 0 ||
          cred.uid != my_uid) {
        ::close(fd);
        fail_loud("init", "SO_PEERCRED uid mismatch on accepted UDS peer");
      }
      std::int32_t peer_rank = -1;
      recv_exact(fd, &peer_rank, sizeof(peer_rank), deadline, "handshake_rank");
      if (peer_rank < 1 || peer_rank >= world_size || peer_fds_[peer_rank] >= 0) {
        ::close(fd);
        fail_loud("init", "invalid or duplicate peer_rank during handshake");
      }
      peer_fds_[peer_rank] = fd;
    }

    ::close(listen_fd_);
    listen_fd_ = -1;

    const std::int32_t ok = 1;
    for (int r = 1; r < world_size; ++r) {
      send_exact(peer_fds_[r], &ok, sizeof(ok), deadline, "handshake_ack");
    }
  } else {
    int fd = -1;
    for (;;) {
      fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0);
      if (fd < 0) fail_loud("init", "socket() failed", errno);
      int err = 0;
      if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0) {
        break;
      }
      err = errno;
      if (err == EINPROGRESS) {
        wait_fd(fd, POLLOUT, deadline, "connect");
        socklen_t len = sizeof(err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) != 0) err = errno;
        if (err == 0) break;
      }
      ::close(fd);
      fd = -1;
      if (err != ENOENT && err != ECONNREFUSED && err != EAGAIN && err != EINTR) {
        fail_loud("init", "connect() failed", err);
      }
      const int rem = remaining_ms(deadline);
      if (rem <= 0) fail_loud("init", "connect() timed out waiting for rank 0", err);
      ::poll(nullptr, 0, std::min(rem, 5));
    }
    ucred cred{};
    socklen_t cred_len = sizeof(cred);
    if (::getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &cred_len) != 0 ||
        cred.uid != ::geteuid()) {
      ::close(fd);
      fail_loud("init", "SO_PEERCRED uid mismatch on connected UDS server");
    }
    peer_fds_[0] = fd;
    const std::int32_t my_rank = rank;
    send_exact(fd, &my_rank, sizeof(my_rank), deadline, "handshake_rank");
    std::int32_t ok = 0;
    recv_exact(fd, &ok, sizeof(ok), deadline, "handshake_ack");
    if (ok != 1) fail_loud("init", "invalid handshake ack from rank 0");
  }

  open_ = true;
}

void Bootstrap::close() noexcept {
  for (int i = 0; i < kMaxRanks; ++i) {
    if (peer_fds_[i] >= 0) {
      ::close(peer_fds_[i]);
      peer_fds_[i] = -1;
    }
  }
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (owns_uds_path_) {
    struct stat st{};
    if (::lstat(uds_path_.c_str(), &st) == 0 && S_ISSOCK(st.st_mode) &&
        static_cast<std::uint64_t>(st.st_dev) == uds_dev_ &&
        static_cast<std::uint64_t>(st.st_ino) == uds_ino_) {
      ::unlink(uds_path_.c_str());
    }
    owns_uds_path_ = false;
    uds_dev_ = 0;
    uds_ino_ = 0;
  }
  open_ = false;
}

void Bootstrap::allgather(const void* send_buf, void* recv_buf, std::size_t bytes_per_rank) {
  if (!open_) fail_loud("allgather", "Bootstrap is not open");
  if (bytes_per_rank == 0) return;
  if (send_buf == nullptr || recv_buf == nullptr) {
    fail_loud("allgather", "null send_buf or recv_buf");
  }

  if (world_size_ == 1) {
    std::memmove(recv_buf, send_buf, bytes_per_rank);
    return;
  }

  const TimePoint deadline = Clock::now() + std::chrono::milliseconds(timeout_ms_);
  auto* dst = static_cast<unsigned char*>(recv_buf);
  const std::size_t total_bytes = bytes_per_rank * static_cast<std::size_t>(world_size_);

  if (rank_ == 0) {
    std::memmove(dst, send_buf, bytes_per_rank);
    for (int r = 1; r < world_size_; ++r) {
      recv_exact(peer_fds_[r], dst + static_cast<std::size_t>(r) * bytes_per_rank,
                 bytes_per_rank, deadline, "allgather_gather");
    }
    for (int r = 1; r < world_size_; ++r) {
      send_exact(peer_fds_[r], dst, total_bytes, deadline, "allgather_bcast");
    }
  } else {
    send_exact(peer_fds_[0], send_buf, bytes_per_rank, deadline, "allgather_send");
    recv_exact(peer_fds_[0], recv_buf, total_bytes, deadline, "allgather_recv");
  }
}

void Bootstrap::allgather_fds(const int* send_fds, int num_fds, int* recv_fds) {
  if (!open_) fail_loud("allgather_fds", "Bootstrap is not open");
  if (num_fds <= 0 || num_fds > kMaxFdsPerRank) {
    fail_loud("allgather_fds", "num_fds out of range [1, 16]");
  }
  if (send_fds == nullptr || recv_fds == nullptr) {
    fail_loud("allgather_fds", "null send_fds or recv_fds");
  }
  for (int i = 0; i < num_fds; ++i) {
    if (send_fds[i] < 0) fail_loud("allgather_fds", "negative fd in send_fds");
  }

  if (world_size_ == 1) {
    for (int i = 0; i < num_fds; ++i) {
      recv_fds[i] = ::dup(send_fds[i]);
      if (recv_fds[i] < 0) fail_loud("allgather_fds", "dup() failed", errno);
    }
    return;
  }

  const TimePoint deadline = Clock::now() + std::chrono::milliseconds(timeout_ms_);
  const int total_fds = world_size_ * num_fds;

  if (rank_ == 0) {
    for (int i = 0; i < num_fds; ++i) {
      recv_fds[i] = ::dup(send_fds[i]);
      if (recv_fds[i] < 0) fail_loud("allgather_fds", "dup() failed", errno);
    }
    for (int r = 1; r < world_size_; ++r) {
      recv_fds_msg(peer_fds_[r], recv_fds + r * num_fds, num_fds, deadline);
    }
    for (int r = 1; r < world_size_; ++r) {
      send_fds_msg(peer_fds_[r], recv_fds, total_fds, deadline);
    }
  } else {
    send_fds_msg(peer_fds_[0], send_fds, num_fds, deadline);
    recv_fds_msg(peer_fds_[0], recv_fds, total_fds, deadline);
  }
}

void Bootstrap::barrier() {
  if (!open_) fail_loud("barrier", "Bootstrap is not open");
  if (world_size_ == 1) return;

  const TimePoint deadline = Clock::now() + std::chrono::milliseconds(timeout_ms_);
  std::uint8_t token = 0x5A;
  if (rank_ == 0) {
    for (int r = 1; r < world_size_; ++r) {
      std::uint8_t got = 0;
      recv_exact(peer_fds_[r], &got, 1, deadline, "barrier_in");
      if (got != token) fail_loud("barrier", "corrupted barrier token");
    }
    for (int r = 1; r < world_size_; ++r) {
      send_exact(peer_fds_[r], &token, 1, deadline, "barrier_out");
    }
  } else {
    send_exact(peer_fds_[0], &token, 1, deadline, "barrier_in");
    std::uint8_t got = 0;
    recv_exact(peer_fds_[0], &got, 1, deadline, "barrier_out");
    if (got != token) fail_loud("barrier", "corrupted barrier token");
  }
}

}  // namespace minicomm
