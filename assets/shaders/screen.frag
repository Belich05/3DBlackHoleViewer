#version 330 core
in vec2 TexCoords;
out vec4 FragColor;
uniform sampler2D screenTexture;
void main() {
    FragColor = vec4(1.0, 0.0, 0.0, 1.0);  // Solid red
    // FragColor = texture(screenTexture, TexCoords);
}
