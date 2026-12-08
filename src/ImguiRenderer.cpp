#include "ImguiRenderer.h"
#include "Renderer.h"
#include "CameraController.h"
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "KerrMath.h"

ImguiRenderer::ImguiRenderer(GLFWwindow* window, Renderer* renderer, CameraController* cameraController)
    : m_window(window), m_renderer(renderer), m_cameraController(cameraController) {

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    // docking requires the imgui docking branch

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
    // main window with the 3D viewport
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(800, 600), ImGuiCond_Always);
    ImGui::Begin("3D Viewport");

    ImVec2 viewportSize = ImGui::GetContentRegionAvail();
    static ImVec2 lastSize = ImVec2(0, 0);

    if (viewportSize.x > 0 && viewportSize.y > 0) {
        // resize the renderer with the viewport
        if (viewportSize.x != lastSize.x || viewportSize.y != lastSize.y) {
            m_renderer->resize((int)viewportSize.x, (int)viewportSize.y);
            lastSize = viewportSize;
        }

        // show the CUDA-rendered texture
        ImGui::Image(
            (void*)(intptr_t)m_renderer->getCudaTexture(),
            viewportSize,
            ImVec2(0, 1), ImVec2(1, 0) // flip Y
        );

        // is the mouse over the viewport
        m_viewportHovered = ImGui::IsItemHovered();
    }
    ImGui::End();

    // extra UI panels
    ImGui::SetNextWindowPos(ImVec2(700, 500), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(250, 500), ImGuiCond_FirstUseEver);
    ImGui::Begin("Properties");
    ImGui::Text("FPS: %.1f", ImGui::GetIO().Framerate);
    ImGui::Text("Resolution: %dx%d", (int)lastSize.x, (int)lastSize.y);
    ImGui::Text("Pitch (Z): %.1f°", m_cameraController->getPitch());

    float a_rt = m_renderer->getBlackholeSpin();
    float M_rt = 1.0f;  // mass in geometric units, as in Ray.cu

    ImGui::Separator();
    ImGui::Text("Black Hole Parameters:");
    ImGui::Text("  M = %.2f", M_rt);
    ImGui::Text("  a = %.3f (a/M = %.3f)", a_rt, a_rt / M_rt);

    ImGui::Separator();
    ImGui::Text("Computed Values:");
    ImGui::Text("  Event Horizon r+ = %.4f M", kerr::event_horizon(a_rt, M_rt));
    ImGui::Text("  ISCO = %.4f M", kerr::isco_radius(a_rt));

    ImGui::Separator();
    ImGui::Text("Photon Sphere (equatorial):");
    ImGui::Text("  Prograde:   r_ph = %.4f M", kerr::photon_orbit_radius(a_rt, M_rt, true));
    ImGui::Text("  Retrograde: r_ph = %.4f M", kerr::photon_orbit_radius(a_rt, M_rt, false));

    ImGui::Separator();

    bool renderEnabled = m_renderer->isRenderEnabled();
    if (ImGui::Checkbox("Enable Rendering", &renderEnabled)) {
        m_renderer->setRenderEnabled(renderEnabled);
    }

    bool useDiskTexture = m_renderer->isUsingDiskTexture();
    if (ImGui::Checkbox("Use Disk Texture", &useDiskTexture)) {
        m_renderer->setUseDiskTexture(useDiskTexture);
    }

    bool useBgTexture = m_renderer->isUsingBackgroundTexture();
    if (ImGui::Checkbox("Use Background Texture", &useBgTexture)) {
        m_renderer->setUseBackgroundTexture(useBgTexture);
    }

    bool enableTAA = m_renderer->isTAAEnabled();
    if (ImGui::Checkbox("Enable TAA", &enableTAA)) {
        m_renderer->setEnableTAA(enableTAA);
    }

    float diskTemp = m_renderer->getDiskTempMax();
    if (ImGui::SliderFloat("Disk Temp (K)", &diskTemp, 1500.0f, 30000.0f, "%.0f K")) {
        m_renderer->setDiskTempMax(diskTemp);
    }

    float exposure = m_renderer->getExposure();
    if (ImGui::SliderFloat("Exposure", &exposure, 0.1f, 50.0f, "%.1f", ImGuiSliderFlags_Logarithmic)) {
        m_renderer->setExposure(exposure);
    }

    float spin = m_renderer->getBlackholeSpin();
    if (ImGui::SliderFloat("BH Spin (a)", &spin, 0.0f, 0.998f, "%.3f")) {
        m_renderer->setBlackholeSpin(spin);
    }

    float diskH0 = m_renderer->getDiskH0();
    if (ImGui::SliderFloat("Disk H/R", &diskH0, 0.001f, 0.1f, "%.3f")) {
        m_renderer->setDiskH0(diskH0);
    }

    bool thick = m_renderer->isOpticallyThick();
    if (ImGui::Checkbox("Optically thick disk", &thick)) {
        m_renderer->setOpticallyThick(thick);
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