// 엔진과 무관한 순수 C++ 게임 규칙 코드.
// Godot 헤더를 포함하지 않는다. 엔진을 바꿔도 이 폴더는 그대로 옮겨 쓸 수 있다.
#pragma once

#include <cstddef>

namespace zs::core {

constexpr const char *kVersion = "zs_core 0.1.0";

// 데이터 전달 경로 확인용 예제 계산. Phase 2부터 좀비 군집 계산이 이 폴더에 들어온다.
double sum_of_squares(const float *values, std::size_t count);

} // namespace zs::core
