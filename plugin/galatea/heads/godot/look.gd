extends SceneTree
## Stills of a head: Godot --path . --script look.gd -- JOB.json     {"glb", "out", "high", "gain", "views": [[name, turn, height, away, width, to the right], ...]}

const Head := preload("res://galatea_head.gd")


func _initialize() -> void:
	_go.call_deferred()


func _go() -> void:
	var job: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(OS.get_cmdline_user_args()[0]))
	RenderingServer.sub_surface_scattering_set_quality(RenderingServer.SUB_SURFACE_SCATTERING_QUALITY_MEDIUM)
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	if doc.append_from_file(job["glb"], state) != OK:
		printerr("LOOK the file does not load: ", job["glb"])
		quit(1)
		return
	var view := SubViewport.new()
	view.size = Vector2i(900, 1100)
	view.msaa_3d = Viewport.MSAA_4X
	view.own_world_3d = true
	view.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	root.add_child(view)
	_light(view)
	var head := doc.generate_scene(state)
	view.add_child(head)
	print("LOOK materials set: ", Head.dress(head))
	var cam := Camera3D.new()
	view.add_child(cam)
	cam.current = true
	for v in job["views"]:
		head.rotation_degrees.y = v[1]
		var at := Vector3(float(v[5]) if v.size() > 5 else 0.0, float(job["high"]) + float(v[2]), 0)
		cam.fov = rad_to_deg(2.0 * atan(float(v[4]) * 1100.0 / 900.0 / 2.0 / float(v[3])))
		cam.look_at_from_position(at + Vector3(0, 0, v[3]), at)
		for i in 6:
			await process_frame
		var out := "%s/%s.png" % [job["out"], v[0]]
		if view.get_texture().get_image().save_png(out) != OK:
			printerr("LOOK cannot write ", out)
			quit(1)
			return
		print("LOOK ", out)
	quit()


## one soft key from the upper left, a grey room round it: near the light the portraits are asked for
func _light(to: Node) -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.62, 0.63, 0.65)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(1, 1, 1)
	env.ambient_light_energy = 0.43
	env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	env.ssao_enabled = true
	env.ssao_radius = 0.12
	env.ssao_intensity = 1.2
	var world := WorldEnvironment.new()
	world.environment = env
	to.add_child(world)
	var key := DirectionalLight3D.new()
	key.rotation_degrees = Vector3(-32, -34, 0)
	key.light_energy = 0.9
	key.light_angular_distance = 6.0
	key.shadow_enabled = true
	key.shadow_blur = 2.0
	key.directional_shadow_max_distance = 6.0
	to.add_child(key)
