#include "ImguiRenderer.h"
#include "Renderer.h"
#include "CameraController.h"
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include <cmath>

// Параметри чорної діри (мають збігатися з Ray.cu)
namespace BlackHoleParams {
    constexpr float M = 1.0f;      // Маса
    constexpr float a = 0.9f;      // Спін (0 = Schwarzschild)

    // Горизонт подій: r+ = M + sqrt(M² - a²)
    inline float eventHorizon() {
        return M + std::sqrt(M * M - a * a);
    }

    // ISCO (Innermost Stable Circular Orbit)
    inline float isco() {
        float sign = (a >= 0) ? 1.0f : -1.0f;
        float abs_a = std::abs(a);
        float z1 = 1.0f + std::pow(1.0f - abs_a*abs_a, 1.0f/3.0f)
                        * (std::pow(1.0f + abs_a, 1.0f/3.0f) + std::pow(1.0f - abs_a, 1.0f/3.0f));
        float z2 = std::sqrt(3.0f * abs_a*abs_a + z1*z1);
        return 3.0f + z2 - sign * std::sqrt((3.0f - z1) * (3.0f + z1 + 2.0f * z2));
    }

    // Радіус фотонної сфери на екваторі
    // r_ph = 2M * (1 + cos(2/3 * arccos(∓a/M)))
    inline float photonSphere(bool prograde) {
        float arg = prograde ? (-a / M) : (a / M);
        arg = std::max(-1.0f, std::min(1.0f, arg));
        float angle = std::acos(arg);
        return 2.0f * M * (1.0f + std::cos(2.0f / 3.0f * angle));
    }
}

ImguiRenderer::ImguiRenderer(GLFWwindow* window, Renderer* renderer, CameraController* cameraController)
    : m_window(window), m_renderer(renderer), m_cameraController(cameraController) {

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
    ImGui::Text("Pitch (Z): %.1f°", m_cameraController->getPitch());

    float a_rt = m_renderer->getBlackholeSpin();
    float M_rt = BlackHoleParams::M;

    ImGui::Separator();
    ImGui::Text("Black Hole Parameters:");
    ImGui::Text("  M = %.2f", M_rt);
    ImGui::Text("  a = %.3f (a/M = %.3f)", a_rt, a_rt / M_rt);

    ImGui::Separator();
    ImGui::Text("Computed Values:");
    float rPlus = M_rt + std::sqrt(M_rt * M_rt - a_rt * a_rt);
    ImGui::Text("  Event Horizon r+ = %.4f M", rPlus);

    // ISCO (CPU)
    {
        float sign = (a_rt >= 0) ? 1.0f : -1.0f;
        float abs_a = std::abs(a_rt);
        float z1 = 1.0f + std::pow(1.0f - abs_a*abs_a, 1.0f/3.0f)
                        * (std::pow(1.0f + abs_a, 1.0f/3.0f) + std::pow(1.0f - abs_a, 1.0f/3.0f));
        float z2 = std::sqrt(3.0f * abs_a*abs_a + z1*z1);
        float isco = 3.0f + z2 - sign * std::sqrt((3.0f - z1) * (3.0f + z1 + 2.0f * z2));
        ImGui::Text("  ISCO = %.4f M", isco);
    }

    ImGui::Separator();
    ImGui::Text("Photon Sphere (equatorial):");
    {
        auto photonR = [&](bool prograde) {
            float arg = prograde ? (-a_rt / M_rt) : (a_rt / M_rt);
            arg = std::max(-1.0f, std::min(1.0f, arg));
            return 2.0f * M_rt * (1.0f + std::cos(2.0f / 3.0f * std::acos(arg)));
        };
        ImGui::Text("  Prograde:   r_ph = %.4f M", photonR(true));
        ImGui::Text("  Retrograde: r_ph = %.4f M", photonR(false));
    }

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