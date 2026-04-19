#pragma once

#include <JuceHeader.h>

#include "PluginProcessor.h"

class OctaveFilterAudioProcessorEditor final : public juce::AudioProcessorEditor,
                                               private juce::Timer
{
public:
    explicit OctaveFilterAudioProcessorEditor(OctaveFilterAudioProcessor&);
    ~OctaveFilterAudioProcessorEditor() override = default;

    void paint(juce::Graphics&) override;
    void resized() override;

private:
    using SliderAttachment = juce::AudioProcessorValueTreeState::SliderAttachment;
    using ComboAttachment = juce::AudioProcessorValueTreeState::ComboBoxAttachment;
    using ButtonAttachment = juce::AudioProcessorValueTreeState::ButtonAttachment;

    class ResponsePlot;

    OctaveFilterAudioProcessor& processorRef;

    juce::Label titleLabel;
    std::unique_ptr<ResponsePlot> responsePlot;

    juce::Label modeLabel;
    juce::ComboBox modeBox;

    juce::Label topologyLabel;
    juce::ComboBox topologyBox;

    juce::Label precisionLabel;
    juce::ComboBox precisionBox;

    juce::Label frequencyLabel;
    juce::Slider frequencySlider;
    juce::Label frequencyValueLabel;

    juce::ToggleButton isoSnapButton;

    juce::Label orderLabel;
    juce::ComboBox orderBox;

    juce::Label mixLabel;
    juce::Slider mixSlider;

    juce::Label outputLabel;
    juce::Slider outputSlider;

    std::unique_ptr<ComboAttachment> modeAttachment;
    std::unique_ptr<ComboAttachment> topologyAttachment;
    std::unique_ptr<ComboAttachment> precisionAttachment;
    std::unique_ptr<SliderAttachment> frequencyAttachment;
    std::unique_ptr<ButtonAttachment> snapAttachment;
    std::unique_ptr<ComboAttachment> orderAttachment;
    std::unique_ptr<SliderAttachment> mixAttachment;
    std::unique_ptr<SliderAttachment> outputAttachment;

    void configureSlider(juce::Slider& slider);
    void configureLabel(juce::Label& label, const juce::String& text);
    void timerCallback() override;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(OctaveFilterAudioProcessorEditor)
};
