## 섬 지문: 같은 시드로 만든 땅이 두 컴퓨터에서 정말 같은지 청크 몇 개의 내용을 모두 섞은 값으로 견준다.
## 땅·나무·건물은 보내지 않고 각자 만들므로, 하나라도 다르면 벽 속을 걷거나 허공을 캐게 된다.
class_name IslandPrint
extends RefCounted

const PLACES := 2


## 작업 스레드에서 불러도 된다(지형 생성기를 따로 만든다). 1초쯤 걸린다.
static func of(world: int, island_seed: int) -> String:
	var gen := TerrainGen.new(DataFiles.load_dict("res://data/world.json")["terrain"], {}, world, island_seed)
	var spots: Array[Vector2i] = [Vector2i.ZERO]
	if gen.island != null:
		for f: Dictionary in gen.atlas.facilities().slice(0, PLACES):
			spots.append(gen.chunk_of_xz(f["center"]))
	var h := HashingContext.new()
	h.start(HashingContext.HASH_SHA256)
	for c in spots:
		_mix(ChunkBuilder.build_chunk(gen, c.x, c.y), h)
	return h.finish().hex_encode().left(16)


static func _mix(v: Variant, h: HashingContext) -> void:
	match typeof(v):
		TYPE_DICTIONARY:
			for k: Variant in v:
				h.update(str(k).to_utf8_buffer())
				_mix(v[k], h)
		TYPE_ARRAY:
			h.update(("[%d" % (v as Array).size()).to_utf8_buffer())
			for x: Variant in v:
				_mix(x, h)
		TYPE_OBJECT, TYPE_CALLABLE:  # 메시 같은 물건은 아래 배열들로 만든 것이라 따로 섞지 않는다
			h.update((v as Object).get_class().to_utf8_buffer() if typeof(v) == TYPE_OBJECT and v != null else PackedByteArray([0]))
		_:
			h.update(var_to_bytes(v))
