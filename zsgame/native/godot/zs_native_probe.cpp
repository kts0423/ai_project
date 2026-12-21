#include "zs_native_probe.h"

#include "../core/zs_core.h"

#include <godot_cpp/core/class_db.hpp>

namespace godot {

void ZSNativeProbe::_bind_methods() {
	ClassDB::bind_method(D_METHOD("get_version"), &ZSNativeProbe::get_version);
	ClassDB::bind_method(D_METHOD("sum_of_squares", "values"), &ZSNativeProbe::sum_of_squares);
}

String ZSNativeProbe::get_version() const {
	return String(zs::core::kVersion);
}

double ZSNativeProbe::sum_of_squares(const PackedFloat32Array &values) const {
	return zs::core::sum_of_squares(values.ptr(), static_cast<std::size_t>(values.size()));
}

} // namespace godot
