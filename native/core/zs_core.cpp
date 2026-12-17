#include "zs_core.h"

namespace zs::core {

double sum_of_squares(const float *values, std::size_t count) {
	double total = 0.0;
	for (std::size_t i = 0; i < count; ++i) {
		total += static_cast<double>(values[i]) * static_cast<double>(values[i]);
	}
	return total;
}

} // namespace zs::core
