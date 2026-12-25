shader_type spatial;
render_mode cull_disabled, alpha_to_coverage;
// Strands of hair. The picture holds each hair's tone (r), the way it faces across the strand (g), how deep it lies (b) and its cover (a).
// Hair shines twice: a white band from its outside, pushed towards the root, and a wide band in the hair's own colour that went through it, pushed towards the tip. Both are summed in light(); no light is painted.
// UV2: width there in mm, tone of the whole strand. COLOR.r: how open the place lies, worked out from the other strands and the turn of its lock.
uniform sampler2D hairs : filter_linear_mipmap_anisotropic, repeat_disable;
uniform vec3 root : source_color = vec3(0.32, 0.142, 0.083);
uniform vec3 tip : source_color = vec3(0.42, 0.195, 0.106);
uniform float grain = 0.55; // how much single hairs differ from each other within a strand
uniform float rough = 0.5;
uniform float outer = 0.16; // the white band
uniform float inner = 0.42; // the coloured band
uniform float outer_tight = 190.0;
uniform float inner_tight = 40.0;
uniform float through = 0.35; // light from behind
varying vec2 across;
varying float tone;
varying float open_;
varying float whole; // the inside of a braid: no holes between its hairs
varying vec3 along;
varying float jitter;
varying float seen;
float toss(float n) { return fract(sin(n * 12.9898) * 43758.5453); }
float lanes(float q) { float i = floor(q); float f = fract(q); return mix(toss(i), toss(i + 1.0), f * f * (3.0 - 2.0 * f)); }
void vertex() {
	across = vec2(UV.x * UV2.x, UV2.x);
	tone = UV2.y;
	whole = 1.0 - COLOR.a;
	open_ = COLOR.r;
}
void fragment() {
	vec3 n = normalize(NORMAL); // laid outward by hand, whichever side of the strand is seen
	n = normalize(n + VIEW * max(0.0, 0.15 - dot(n, VIEW)));
	vec2 uv = vec2(across.x / across.y, UV.y);
	vec4 t = texture(hairs, uv);
	t.rgb = mix(t.rgb, vec3(0.42, 0.5, 0.5), whole * smoothstep(0.7, 0.2, t.a));
	float lod = clamp(textureQueryLod(hairs, uv).x, 0.0, 6.0);
	float cut = 0.42 * mix(1.0, 0.45, clamp(lod / 4.0, 0.0, 1.0));
	ALPHA = max(whole, clamp((t.a - cut) / max(fwidth(t.a), 0.02) + 0.5, 0.0, 1.0));
	ALPHA_SCISSOR_THRESHOLD = 0.5;
	ALPHA_ANTIALIASING_EDGE = 0.35;
	ALPHA_TEXTURE_COORDINATE = uv * vec2(textureSize(hairs, 0));
	vec3 x = normalize(TANGENT);
	NORMAL = normalize(n + x * (t.g * 2.0 - 1.0) * 0.35);
	along = normalize(cross(n, x));
	float q = UV.x * 19.0 + floor(tone * 997.0) + sin(UV.y * 11.0 + tone * 60.0) * 0.5; // finer strands within the ribbon, so that it doesn't read as one brush stroke
	float fine = (lanes(q) * 0.6 + lanes(q * 2.7 + 31.0) * 0.4 * clamp(1.6 - fwidth(q * 2.7), 0.0, 1.0) - 0.5 + 0.2 * (1.0 - clamp(1.6 - fwidth(q * 2.7), 0.0, 1.0))) * 2.0;
	jitter = (t.r - 0.5) * 0.20 + (tone - 0.5) * 0.12 + fine * 0.10;
	seen = open_;
	float v = smoothstep(0.0, 1.0, UV.y);
	ALBEDO = mix(root, tip, v) * mix(0.45, 1.35, clamp(tone * (1.0 - grain) + t.r * grain, 0.0, 1.0)) * (1.0 + 0.42 * fine) * mix(0.5, 1.0, open_);
	ROUGHNESS = rough;
	SPECULAR = 0.12 * open_ * smoothstep(0.05, 0.55, dot(n, VIEW)); // the sky only, faintly
	AO = mix(0.3, 1.0, t.b) * mix(0.45, 1.0, open_);
	AO_LIGHT_AFFECT = 0.3;
}
float band(vec3 t, vec3 h, float tight) {
	float th = dot(t, h);
	return smoothstep(-1.0, 0.0, th) * pow(max(1.0 - th * th, 0.0), tight * 0.5);
}
void light() {
	vec3 h = normalize(VIEW + LIGHT);
	float nl = dot(NORMAL, LIGHT);
	float wrap = clamp((nl + 0.25) / 1.25, 0.0, 1.0);
	float lit = smoothstep(-0.10, 0.35, nl) * mix(0.10, 1.0, seen);
	vec3 up = NORMAL;
	float a = band(normalize(along - up * (0.10 + jitter)), h, outer_tight);
	float b = band(normalize(along + up * (0.16 + jitter)), h, inner_tight);
	vec3 own = sqrt(max(ALBEDO, vec3(0.0)));
	DIFFUSE_LIGHT += LIGHT_COLOR * ATTENUATION * wrap * wrap / PI * 1.15;
	SPECULAR_LIGHT += LIGHT_COLOR * ATTENUATION * lit / PI * (outer * a * mix(vec3(1.0), own * 1.6, 0.65) + mix(own * own, own, 0.18) * inner * b);
	float back = pow(clamp(dot(-LIGHT, VIEW), 0.0, 1.0), 6.0) * through * seen;
	DIFFUSE_LIGHT += LIGHT_COLOR * ATTENUATION * back / PI;
}
