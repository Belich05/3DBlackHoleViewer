#version 330 core
layout(location = 0) in vec2 aPos; // координати [-1,1] квадра

out vec2 uv;

void main() {
    uv = aPos * 0.5 + 0.5; // [0,1] для фрагментного шейдера
    gl_Position = vec4(aPos, 0.0, 1.0);
}
