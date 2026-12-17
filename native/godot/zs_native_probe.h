// Godot 연결부: zs_core의 기능을 GDScript에서 부를 수 있게 노출한다.
#pragma once

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/string.hpp>

namespace godot {

class ZSNativeProbe : public RefCounted {
	GDCLASS(ZSNativeProbe, RefCounted)

protected:
	static void _bind_methods();

public:
	String get_version() const;
	double sum_of_squares(const PackedFloat32Array &values) const;
};

} // namespace godot
