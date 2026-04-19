#include "PluginEditor.h"

namespace
{
constexpr auto panelCornerSize = 18.0f;

float roundUpToMultiple(float value, float multiple)
{
    return std::ceil(value / multiple) * multiple;
}

float roundDownToMultiple(float value, float multiple)
{
    return std::floor(value / multiple) * multiple;
}
} // namespace

class OctaveFilterAudioProcessorEditor::ResponsePlot final : public juce::Component,
                                                             private juce::Timer
{
public:
    explicit ResponsePlot(OctaveFilterAudioProcessor& p) : processor(p), renderThread(*this)
    {
        frequencies.reserve(192);

        for (size_t i = 0; i < 192; ++i)
        {
            const auto proportion = static_cast<double>(i) / 191.0;
            frequencies.push_back(20.0 * std::pow(1000.0, proportion));
        }

        queuedRevision = processor.getResponseRevision();
        renderThread.requestUpdate(queuedRevision);
        startTimerHz(18);
    }

    ~ResponsePlot() override = default;

    void paint(juce::Graphics& g) override
    {
        auto bounds = getLocalBounds().toFloat().reduced(4.0f);

        juce::ColourGradient panelFill(juce::Colour::fromRGB(49, 58, 69),
                                       bounds.getTopLeft(),
                                       juce::Colour::fromRGB(41, 49, 58),
                                       bounds.getBottomLeft(),
                                       false);
        g.setGradientFill(panelFill);
        g.fillRoundedRectangle(bounds, 14.0f);
        g.setColour(juce::Colour::fromRGBA(255, 255, 255, 26));
        g.drawRoundedRectangle(bounds, 14.0f, 1.0f);

        auto plot = bounds.reduced(18.0f, 16.0f);
        if (plot.getWidth() <= 0.0f || plot.getHeight() <= 0.0f)
            return;

        const auto maxMagnitude = responseMagnitudes.empty()
                                      ? 12.0f
                                      : static_cast<float>(*std::max_element(responseMagnitudes.begin(), responseMagnitudes.end()));
        const auto minMagnitude = responseMagnitudes.empty()
                                      ? -36.0f
                                      : static_cast<float>(*std::min_element(responseMagnitudes.begin(), responseMagnitudes.end()));

        auto topDb = juce::jmax(6.0f, roundUpToMultiple(maxMagnitude + 3.0f, 6.0f));
        auto bottomDb = juce::jmin(-24.0f, roundDownToMultiple(minMagnitude - 3.0f, 6.0f));

        if ((topDb - bottomDb) < 30.0f)
            bottomDb = topDb - 30.0f;

        g.setColour(juce::Colour::fromRGBA(204, 217, 225, 44));
        for (auto db = topDb; db >= bottomDb; db -= 6.0f)
        {
            const auto y = juce::jmap(db, topDb, bottomDb, plot.getY(), plot.getBottom());
            g.drawHorizontalLine(static_cast<int>(y), plot.getX(), plot.getRight());
            const auto label = (db > 0.0f ? "+" : "") + juce::String(static_cast<int>(db)) + " dB";
            g.drawText(label,
                       static_cast<int>(plot.getX() + 4.0f),
                       static_cast<int>(y - 10.0f),
                       48,
                       12,
                       juce::Justification::left);
        }

        g.setColour(juce::Colour::fromRGBA(204, 217, 225, 30));
        for (const auto frequency : { 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0 })
        {
            const auto normX = std::log(frequency / 20.0) / std::log(1000.0);
            const auto x = static_cast<float>(plot.getX() + normX * plot.getWidth());
            g.drawVerticalLine(static_cast<int>(x), plot.getY(), plot.getBottom());
        }

        g.setColour(juce::Colour::fromRGBA(255, 255, 255, 70));
        g.drawText("Adaptive response view",
                   static_cast<int>(plot.getRight() - 180.0f),
                   static_cast<int>(plot.getY() - 12.0f),
                   176,
                   12,
                   juce::Justification::right);

        if (responseMagnitudes.empty())
            return;

        juce::Path responsePath;
        for (size_t i = 0; i < responseMagnitudes.size(); ++i)
        {
            const auto x = plot.getX() + (static_cast<float>(i) / static_cast<float>(responseMagnitudes.size() - 1)) * plot.getWidth();
            const auto y = juce::jmap(static_cast<float>(responseMagnitudes[i]), topDb, bottomDb, plot.getY(), plot.getBottom());

            if (i == 0)
                responsePath.startNewSubPath(x, y);
            else
                responsePath.lineTo(x, y);
        }

        juce::Path glowPath(responsePath);
        g.setColour(juce::Colour::fromRGBA(102, 214, 177, 45));
        g.strokePath(glowPath, juce::PathStrokeType(8.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        g.setColour(juce::Colour::fromRGB(102, 214, 177));
        g.strokePath(responsePath, juce::PathStrokeType(2.25f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

private:
    class PlotRenderThread final : private juce::Thread
    {
    public:
        explicit PlotRenderThread(ResponsePlot& ownerPlot)
            : juce::Thread("OctaveFilterResponsePlot"), owner(ownerPlot)
        {
            startThread();
        }

        ~PlotRenderThread() override
        {
            signalThreadShouldExit();
            notify();
            stopThread(1500);
        }

        void requestUpdate(uint64_t revision)
        {
            {
                const std::lock_guard<std::mutex> lock(requestMutex);
                requestedRevision = revision;
                hasPendingRequest = true;
            }

            notify();
        }

        bool fetchCompleted(std::vector<double>& magnitudes, uint64_t& revision)
        {
            const std::lock_guard<std::mutex> lock(resultMutex);

            if (! hasCompletedResult)
                return false;

            magnitudes = completedMagnitudes;
            revision = completedRevision;
            hasCompletedResult = false;
            return true;
        }

    private:
        ResponsePlot& owner;
        std::mutex requestMutex;
        std::mutex resultMutex;
        uint64_t requestedRevision = 0;
        uint64_t completedRevision = 0;
        bool hasPendingRequest = false;
        bool hasCompletedResult = false;
        std::vector<double> completedMagnitudes;

        void run() override
        {
            while (! threadShouldExit())
            {
                uint64_t revisionToRender = 0;
                bool shouldRender = false;

                {
                    const std::lock_guard<std::mutex> lock(requestMutex);
                    if (hasPendingRequest)
                    {
                        revisionToRender = requestedRevision;
                        hasPendingRequest = false;
                        shouldRender = true;
                    }
                }

                if (! shouldRender)
                {
                    wait(100);
                    continue;
                }

                auto renderedMagnitudes = owner.processor.getResponseMagnitudes(owner.frequencies);

                if (threadShouldExit())
                    break;

                {
                    const std::lock_guard<std::mutex> lock(resultMutex);
                    completedMagnitudes = std::move(renderedMagnitudes);
                    completedRevision = revisionToRender;
                    hasCompletedResult = true;
                }
            }
        }
    };

    OctaveFilterAudioProcessor& processor;
    std::vector<double> frequencies;
    std::vector<double> responseMagnitudes;
    PlotRenderThread renderThread;
    uint64_t queuedRevision = 0;

    void timerCallback() override
    {
        const auto currentRevision = processor.getResponseRevision();

        if (currentRevision != queuedRevision)
        {
            queuedRevision = currentRevision;
            renderThread.requestUpdate(currentRevision);
        }

        uint64_t completedRevision = 0;
        std::vector<double> renderedMagnitudes;

        if (renderThread.fetchCompleted(renderedMagnitudes, completedRevision))
        {
            juce::ignoreUnused(completedRevision);
            responseMagnitudes = std::move(renderedMagnitudes);
            repaint();
        }
    }
};

OctaveFilterAudioProcessorEditor::OctaveFilterAudioProcessorEditor(OctaveFilterAudioProcessor& p)
    : AudioProcessorEditor(&p), processorRef(p), responsePlot(std::make_unique<ResponsePlot>(p))
{
    setSize(780, 480);

    titleLabel.setText("Octave Filter", juce::dontSendNotification);
    titleLabel.setFont(juce::FontOptions(32.0f, juce::Font::bold));
    titleLabel.setColour(juce::Label::textColourId, juce::Colours::white);
    addAndMakeVisible(titleLabel);

    addAndMakeVisible(*responsePlot);

    configureLabel(modeLabel, "Band Width");
    modeBox.addItem("Octave", 1);
    modeBox.addItem("1/3 Octave", 2);
    addAndMakeVisible(modeBox);

    configureLabel(topologyLabel, "Topology");
    topologyBox.addItem("Constant-Q", 1);
    topologyBox.addItem("Butterworth Band", 2);
    topologyBox.addItem("Phase-Matched LR", 3);
    topologyBox.addItem("Surgical ISO", 4);
    addAndMakeVisible(topologyBox);

    configureLabel(precisionLabel, "Precision");
    precisionBox.addItem("High FIR", 1);
    precisionBox.addItem("Ultra FIR", 2);
    precisionBox.addItem("Maximum FIR", 3);
    addAndMakeVisible(precisionBox);

    configureLabel(frequencyLabel, "Centre");
    configureSlider(frequencySlider);
    frequencySlider.setSkewFactorFromMidPoint(1000.0);
    frequencySlider.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);

    frequencyValueLabel.setJustificationType(juce::Justification::centredRight);
    frequencyValueLabel.setColour(juce::Label::textColourId, juce::Colour::fromRGB(102, 214, 177));
    frequencyValueLabel.setFont(juce::FontOptions(24.0f, juce::Font::bold));
    addAndMakeVisible(frequencyValueLabel);

    isoSnapButton.setButtonText("Snap to ISO centres");
    isoSnapButton.setColour(juce::ToggleButton::textColourId, juce::Colours::white);
    isoSnapButton.setColour(juce::ToggleButton::tickColourId, juce::Colour::fromRGB(102, 214, 177));
    isoSnapButton.setColour(juce::ToggleButton::tickDisabledColourId, juce::Colour::fromRGB(82, 92, 101));
    addAndMakeVisible(isoSnapButton);

    configureLabel(orderLabel, "Order");
    orderBox.addItem("12 dB/Oct", 1);
    orderBox.addItem("24 dB/Oct", 2);
    orderBox.addItem("36 dB/Oct", 3);
    orderBox.addItem("48 dB/Oct", 4);
    orderBox.addItem("60 dB/Oct", 5);
    orderBox.addItem("72 dB/Oct", 6);
    orderBox.addItem("84 dB/Oct", 7);
    orderBox.addItem("96 dB/Oct", 8);
    addAndMakeVisible(orderBox);

    configureLabel(mixLabel, "Mix");
    configureSlider(mixSlider);
    mixSlider.setTextValueSuffix(" %");

    configureLabel(outputLabel, "Output");
    configureSlider(outputSlider);
    outputSlider.setTextValueSuffix(" dB");

    modeAttachment = std::make_unique<ComboAttachment>(processorRef.apvts, "mode", modeBox);
    topologyAttachment = std::make_unique<ComboAttachment>(processorRef.apvts, "topology", topologyBox);
    precisionAttachment = std::make_unique<ComboAttachment>(processorRef.apvts, "precision", precisionBox);
    frequencyAttachment = std::make_unique<SliderAttachment>(processorRef.apvts, "frequency", frequencySlider);
    snapAttachment = std::make_unique<ButtonAttachment>(processorRef.apvts, "isoSnap", isoSnapButton);
    orderAttachment = std::make_unique<ComboAttachment>(processorRef.apvts, "order", orderBox);
    mixAttachment = std::make_unique<SliderAttachment>(processorRef.apvts, "mix", mixSlider);
    outputAttachment = std::make_unique<SliderAttachment>(processorRef.apvts, "outputGain", outputSlider);

    timerCallback();
    startTimerHz(20);
}

void OctaveFilterAudioProcessorEditor::paint(juce::Graphics& g)
{
    const auto bounds = getLocalBounds().toFloat();

    juce::ColourGradient background(juce::Colour::fromRGB(14, 20, 26),
                                    0.0f,
                                    0.0f,
                                    juce::Colour::fromRGB(38, 49, 58),
                                    bounds.getWidth(),
                                    bounds.getHeight(),
                                    false);
    background.addColour(0.45, juce::Colour::fromRGB(24, 33, 40));
    background.addColour(1.0, juce::Colour::fromRGB(12, 16, 20));
    g.setGradientFill(background);
    g.fillAll();

    auto panelBounds = bounds.reduced(14.0f);
    g.setColour(juce::Colour::fromRGBA(255, 255, 255, 14));
    g.fillRoundedRectangle(panelBounds, panelCornerSize);
    g.setColour(juce::Colour::fromRGBA(255, 255, 255, 30));
    g.drawRoundedRectangle(panelBounds, panelCornerSize, 1.0f);

    auto accent = panelBounds.removeFromBottom(58.0f);
    juce::ColourGradient footer(juce::Colour::fromRGBA(102, 214, 177, 26),
                                accent.getTopLeft(),
                                juce::Colour::fromRGBA(102, 214, 177, 0),
                                accent.getBottomRight(),
                                false);
    g.setGradientFill(footer);
    g.fillRoundedRectangle(accent, panelCornerSize);
}

void OctaveFilterAudioProcessorEditor::resized()
{
    auto bounds = getLocalBounds().reduced(24);

    auto header = bounds.removeFromTop(38);
    titleLabel.setBounds(header);

    bounds.removeFromTop(12);
    responsePlot->setBounds(bounds.removeFromTop(192));

    bounds.removeFromTop(18);

    auto topRow = bounds.removeFromTop(88);
    auto bottomRow = bounds.removeFromTop(110);
    constexpr auto gap = 14;

    auto takeLane = [] (juce::Rectangle<int>& row, int width)
    {
        auto lane = row.removeFromLeft(width);
        row.removeFromLeft(gap);
        return lane;
    };

    auto laneA = takeLane(topRow, 128);
    auto laneB = takeLane(topRow, 190);
    auto laneC = takeLane(topRow, 170);
    auto laneD = takeLane(topRow, 250);
    auto laneE = topRow;

    auto placeControl = [] (juce::Rectangle<int> area, juce::Label& label, juce::Component& control)
    {
        label.setBounds(area.removeFromTop(20));
        area.removeFromTop(8);
        control.setBounds(area.removeFromTop(38));
    };

    placeControl(laneA, modeLabel, modeBox);
    placeControl(laneB, topologyLabel, topologyBox);
    placeControl(laneC, precisionLabel, precisionBox);

    frequencyLabel.setBounds(laneD.removeFromTop(20));
    frequencyValueLabel.setBounds(laneD.removeFromTop(28));
    laneD.removeFromTop(6);
    frequencySlider.setBounds(laneD.removeFromTop(30));

    isoSnapButton.setBounds(laneE.removeFromTop(48));

    auto bottomA = takeLane(bottomRow, 186);
    auto bottomB = takeLane(bottomRow, 220);
    auto bottomC = bottomRow;

    placeControl(bottomA, orderLabel, orderBox);
    placeControl(bottomB, mixLabel, mixSlider);
    placeControl(bottomC, outputLabel, outputSlider);
}

void OctaveFilterAudioProcessorEditor::configureSlider(juce::Slider& slider)
{
    slider.setSliderStyle(juce::Slider::LinearHorizontal);
    slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 88, 22);
    slider.setColour(juce::Slider::trackColourId, juce::Colour::fromRGB(108, 187, 160));
    slider.setColour(juce::Slider::rotarySliderFillColourId, juce::Colour::fromRGB(108, 187, 160));
    slider.setColour(juce::Slider::thumbColourId, juce::Colour::fromRGB(236, 244, 239));
    slider.setColour(juce::Slider::backgroundColourId, juce::Colour::fromRGBA(255, 255, 255, 18));
    slider.setColour(juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
    slider.setColour(juce::Slider::textBoxTextColourId, juce::Colours::white);
    slider.setColour(juce::Slider::textBoxBackgroundColourId, juce::Colour::fromRGBA(255, 255, 255, 24));
    addAndMakeVisible(slider);
}

void OctaveFilterAudioProcessorEditor::configureLabel(juce::Label& label, const juce::String& text)
{
    label.setText(text, juce::dontSendNotification);
    label.setColour(juce::Label::textColourId, juce::Colour::fromRGB(205, 216, 224));
    addAndMakeVisible(label);
}

void OctaveFilterAudioProcessorEditor::timerCallback()
{
    frequencyValueLabel.setText(processorRef.getFrequencyLabelText(), juce::dontSendNotification);
}
