extends RefCounted
## Puts Galatea's skin, lash and hair materials on a head that was loaded from its GLB.
## Copy this file, the three .gdshader files, pores.png and strands.png into one folder of your project, then:
##     const Head := preload("res://galatea/galatea_head.gd")
##     Head.dress($MyHead)                       # skin, ears, lashes, brows, strands, found by the names of their materials
##     Head.dress($MyHead, {"spread": 0.1})      # any uniform of skin.gdshader
## Forward+ is needed for the light under the skin (Project Settings > Rendering > Subsurface Scattering: quality Medium).

static func dress(root: Node, skin := {}, strands := {}) -> int:
	var here := _folder()
	var done := 0
	for node in root.find_children("*", "MeshInstance3D", true, false):
		for i in node.mesh.get_surface_count():
			var m: Material = node.mesh.surface_get_material(i)
			if not m is BaseMaterial3D:
				continue
			var name := m.resource_name
			var own: ShaderMaterial = null
			if name == "face" or name.begins_with("ear"):
				own = _skin(here, m, name != "face", skin)
			elif name in ["lashes", "brows"]:
				own = _shader(here + "/hairs.gdshader")
				node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			elif name == "strands":
				own = _shader(here + "/strands.gdshader")
				own.set_shader_parameter("hairs", _picture(here + "/strands.png"))
				for k in strands:
					own.set_shader_parameter(k, strands[k])
			elif name.begins_with("eye_"):
				m.ao_light_affect = 0.75  # the lids shade the eye in the sun too
			elif name == "mouth":
				m.metallic_specular = 0.0
			if own:
				node.set_surface_override_material(i, own)
				done += 1
	return done


static func _folder() -> String:
	return (new() as RefCounted).get_script().resource_path.get_base_dir()


static func _shader(path: String) -> ShaderMaterial:
	var m := ShaderMaterial.new()
	m.shader = load(path)
	return m


static func _picture(path: String) -> Texture2D:
	if ResourceLoader.exists(path):
		return load(path)
	var im := Image.load_from_file(ProjectSettings.globalize_path(path))
	im.generate_mipmaps()
	return ImageTexture.create_from_image(im)


static func _skin(here: String, was: BaseMaterial3D, both_sides: bool, set: Dictionary) -> ShaderMaterial:
	var m := _shader(here + "/skin.gdshader")
	m.set_shader_parameter("pores", _picture(here + "/pores.png"))
	m.set_shader_parameter("colour", was.albedo_texture)
	if was.roughness_texture:
		m.set_shader_parameter("orm", was.roughness_texture)
	if was.normal_texture:
		m.set_shader_parameter("relief", was.normal_texture)
	for k in set:
		m.set_shader_parameter(k, set[k])
	if both_sides:
		m.set_shader_parameter("thin", 0.5)
		m.set_shader_parameter("pore", 0.0)
		m.set_shader_parameter("oil", 0.0)
	return m
