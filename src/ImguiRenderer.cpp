#include "ImguiRenderer.h"
#include "Renderer.h"
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

ImguiRenderer::ImguiRenderer(GLFWwindow* window, Renderer* renderer)
    : m_window(window), m_renderer(renderer) {

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    // Docking потребує imgui docking branch

    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOpenGL(window, false);  // false = don't install callbacks
    ImGui_ImplOpenGL3_Init("#version 330 core");
}

ImguiRenderer::~ImguiRenderer() {
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

void ImguiRenderer::newFrame() {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

void ImguiRenderer::render() {
    // Головне вікно з 3D viewport'ом
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(800, 600), ImGuiCond_Always);
    ImGui::Begin("3D Viewport");

    ImVec2 viewportSize = ImGui::GetContentRegionAvail();
    static ImVec2 lastSize = ImVec2(0, 0);

    if (viewportSize.x > 0 && viewportSize.y > 0) {
        // Зміна розміру renderer'а при зміні viewport
        if (viewportSize.x != lastSize.x || viewportSize.y != lastSize.y) {
            m_renderer->resize((int)viewportSize.x, (int)viewportSize.y);
            lastSize = viewportSize;
        }

        // Відображення CUDA-rendered texture
        ImGui::Image(
            (void*)(intptr_t)m_renderer->getCudaTexture(),
            viewportSize,
            ImVec2(0, 1), ImVec2(1, 0) // flip Y координату
        );

        // Перевірка чи миша над viewport
        m_viewportHovered = ImGui::IsItemHovered();
    }
    ImGui::End();

    // Додаткові UI панелі
    ImGui::SetNextWindowPos(ImVec2(700, 500), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(250, 500), ImGuiCond_FirstUseEver);
    ImGui::Begin("Properties");
    ImGui::Text("FPS: %.1f", ImGui::GetIO().Framerate);
    ImGui::Text("Resolution: %dx%d", (int)lastSize.x, (int)lastSize.y);

    ImGui::Separator();

    bool renderEnabled = m_renderer->isRenderEnabled();
    if (ImGui::Checkbox("Enable Rendering", &renderEnabled)) {
        m_renderer->setRenderEnabled(renderEnabled);
    }
    ImGui::End();

    ImGui::Render();
    int display_w, display_h;
    glfwGetFramebufferSize(m_window, &display_w, &display_h);
    glViewport(0, 0, display_w, display_h);
    glClearColor(0.45f, 0.55f, 0.60f, 1.00f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

}
void ImguiRenderer::shutdown(){
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}