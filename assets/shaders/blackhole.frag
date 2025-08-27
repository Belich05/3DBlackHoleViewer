
#version 330 core
in vec3 FragPos;
in vec3 Normal;
in vec2 TexCoord;

out vec4 FragColor;

uniform vec3 objectColor;
uniform bool isEventHorizon;

void main() {
    if (isEventHorizon) {
        FragColor = vec4(0.0, 0.0, 0.0, 1.0);
    } else {
        float dist = length(TexCoord - vec2(0.5));
        vec3 diskColor = mix(vec3(1.0, 0.8, 0.2), vec3(1.0, 0.3, 0.0), dist);
        FragColor = vec4(diskColor * objectColor, 1.0);
    }
}