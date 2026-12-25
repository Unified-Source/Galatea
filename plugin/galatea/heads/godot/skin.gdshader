shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx, sss_mode_skin;
// Skin. Everything is the engine's own:
// light that spreads under the skin (SSS_STRENGTH, skin mode: red goes farthest), two shines (the skin's own, rough; the oil on it, tighter; the engine's CLEARCOAT can only be glass, so light() below is the engine's own sum with the shine taken twice),
// the head's normal picture with the portrait's fine relief, and pores laid over it from a small picture that repeats.
uniform sampler2D colour : source_color, filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D orm : hint_default_white, filter_linear_mipmap_anisotropic, repeat_disable; // r shade, g roughness, b how many pores
uniform sampler2D relief : hint_normal, filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D pores : hint_default_white, filter_linear_mipmap_anisotropic, repeat_enable; // rg direction, b depth
uniform float tiles = 19.0;
uniform float pore = 0.42;
uniform float relief_by = 1.0;
uniform float spread = 0.17;  // how far the light goes under the skin
uniform float spec = 0.42;
uniform float rough_by = 1.0;
uniform float oil = 0.30;     // the oil's part of the shine
uniform float oil_rough = 0.36;
uniform float thin = 0.0;     // light through it from behind (ears)
varying float own_f0;
varying float oily;
varying float wide;
void fragment() {
	vec4 m = texture(orm, UV);
	vec3 n = texture(relief, UV).rgb * 2.0 - 1.0;
	n.z = sqrt(max(0.0, 1.0 - dot(n.xy, n.xy)));
	n.xy *= relief_by;
	vec3 a = texture(pores, UV * tiles).rgb;
	vec3 b = texture(pores, UV * tiles * 0.37 + vec2(0.31, 0.17)).rgb;
	float p = pore * m.b;
	n.xy += ((a.rg * 2.0 - 1.0) + (b.rg * 2.0 - 1.0) * 0.7) * p;
	NORMAL_MAP = normalize(n) * 0.5 + 0.5;
	NORMAL_MAP_DEPTH = 1.0;
	float pit = mix(1.0, a.b * b.b, clamp(p, 0.0, 1.0));
	ALBEDO = texture(colour, UV).rgb * mix(0.86, 1.0, pit);
	ROUGHNESS = clamp(m.g * rough_by, 0.05, 1.0);
	float gone = smoothstep(0.0, 4.5, textureQueryLod(pores, UV * tiles).x); // pores too small to see still scatter the shine: it grows wider instead of glassy
	ROUGHNESS = pow(min(pow(ROUGHNESS, 4.0) + 0.037 * p * p * gone, 1.0), 0.25);
	wide = 0.037 * p * p * gone;
	SPECULAR = spec * mix(0.55, 1.0, pit) * m.r;
	oily = oil * max(smoothstep(0.30, 0.95, m.b), smoothstep(0.42, 0.36, m.g)) * pit; // brow, nose, chin; and the lips
	own_f0 = 0.16 * SPECULAR * SPECULAR;
	AO = m.r;
	AO_LIGHT_AFFECT = 0.25;
	SSS_STRENGTH = spread;
	BACKLIGHT = ALBEDO * vec3(1.0, 0.35, 0.22) * thin;
}
float shine(float nh, float nl, float nv, float rough) {
	float al = rough * rough;
	float a = nh * al;
	float k = al / (1.0 - nh * nh + a * a);
	return k * k / PI * 0.5 / mix(2.0 * nl * nv, nl + nv, al);
}
void light() {
	vec3 h = normalize(VIEW + LIGHT);
	float nl = dot(NORMAL, LIGHT);
	float cl = clamp(nl, 0.0, 1.0);
	float nv = max(dot(NORMAL, VIEW), 1e-4);
	float nh = clamp(dot(NORMAL, h), 0.0, 1.0);
	float lh = clamp(dot(LIGHT, h), 0.0, 1.0);
	float fd = 2.0 * lh * lh * ROUGHNESS - 0.5; // Burley, as the engine has it
	vec3 on = LIGHT_COLOR * ATTENUATION;
	DIFFUSE_LIGHT += on * (cl / PI * (1.0 + fd * pow(1.0 - nv, 5.0)) * (1.0 + fd * pow(1.0 - cl, 5.0)) + BACKLIGHT * clamp(-nl, 0.0, 1.0) / PI);
	float f = own_f0 + (clamp(own_f0 * 16.5, 0.0, 1.0) - own_f0) * pow(1.0 - lh, 5.0);
	SPECULAR_LIGHT += on * SPECULAR_AMOUNT * cl * f * mix(shine(nh, cl, nv, ROUGHNESS), shine(nh, cl, nv, pow(pow(oil_rough, 4.0) + wide, 0.25)), oily);
}
