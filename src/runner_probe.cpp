#include <cstdio>
#include "github_runner_zen_turbo.hpp"

int main() {
    const auto hw  = vesper::gh_runner::detect_host_hw();
    const auto cfg = vesper::gh_runner::CloudBatchConfig::for_host(hw);
    std::puts(vesper::gh_runner::format_runner_banner(hw, cfg).c_str());
    return 0;
}
