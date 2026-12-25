shader_type spatial;
render_mode cull_disabled, depth_draw_never, blend_mix, specular_schlick_ggx;
// Single hairs of lashes and brows. UV.x: which edge of the hair, UV.y: root to tip; UV2: its width there in mm, its tone; COLOR.rgb its own colour (linear); TANGENT: across the hair.
// A hair finer than a picture point is drawn one point wide and so much the fainter: it neither breaks into dots nor flickers, and goes away by itself with the distance.
uniform float least = 1.3; // picture points
varying float side;
varying float faint;
void vertex() {
	side = UV.x < 0.5 ? -1.0 : 1.0;
	float far = -(MODELVIEW_MATRIX * vec4(VERTEX, 1.0)).z;
	float point = 2000.0 * far / (PROJECTION_MATRIX[1][1] * VIEWPORT_SIZE.y); // mm for one point
	float w = max(UV2.x, least * abs(point));
	VERTEX += TANGENT * side * (w - UV2.x) * 0.0005;
	faint = UV2.x / w;
}
void fragment() {
	NORMAL = normalize(NORMAL);
	ALBEDO = COLOR.rgb;
	ROUGHNESS = 0.6;
	SPECULAR = 0.2;
	ALPHA = pow(max(faint, 0.0), 0.75) * (1.0 - smoothstep(0.45, 1.0, abs(side))) * (1.0 - smoothstep(0.8, 1.0, UV.y) * 0.6);
}
