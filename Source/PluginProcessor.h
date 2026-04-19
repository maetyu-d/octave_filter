#pragma once

#include <array>
#include <utility>
#include <vector>

#include <JuceHeader.h>

class OctaveFilterAudioProcessor final : public juce::AudioProcessor
{
public:
    OctaveFilterAudioProcessor();
    ~OctaveFilterAudioProcessor() override = default;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;

    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override;

    const juce::String getName() const override;
    bool acceptsMidi() const override;
    bool producesMidi() const override;
    bool isMidiEffect() const override;
    double getTailLengthSeconds() const override;

    int getNumPrograms() override;
    int getCurrentProgram() override;
    void setCurrentProgram(int index) override;
    const juce::String getProgramName(int index) override;
    void changeProgramName(int index, const juce::String& newName) override;

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState apvts;

    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();
    juce::String getFrequencyLabelText() const;
    std::vector<double> getResponseMagnitudes(const std::vector<double>& frequencies) const;

private:
    using Filter = juce::dsp::IIR::Filter<float>;
    using Coefficients = juce::dsp::IIR::Coefficients<float>;

    enum class FilterMode
    {
        octave = 0,
        thirdOctave = 1
    };

    enum class FilterTopology
    {
        constantQ = 0,
        butterworth = 1,
        linkwitzRiley = 2
    };

    static constexpr size_t maxChannels = 2;
    static constexpr size_t maxStages = 4;

    struct FilterBank
    {
        std::array<Filter, maxStages> highPass {};
        std::array<Filter, maxStages> lowPass {};
        std::array<Filter, maxStages> bandPass {};
    };

    std::array<FilterBank, maxChannels> filterBanks;

    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Multiplicative> smoothedFrequency;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> smoothedMix;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> smoothedOutputGain;

    double currentSampleRate = 44100.0;
    int currentStageCount = 1;
    FilterMode currentMode = FilterMode::octave;
    FilterTopology currentTopology = FilterTopology::constantQ;
    bool isoSnapEnabled = true;
    float configuredFrequencyHz = -1.0f;
    float configuredLowerCutoffHz = -1.0f;
    float configuredUpperCutoffHz = -1.0f;

    void syncSmoothersImmediately();
    void updateSmoothers();
    void updateFilterConfiguration(bool forceReset = false);
    void resetFilters();
    float getEffectiveFrequencyHz(float rawFrequency) const;
    std::pair<float, float> getBandEdges(float centreFrequency) const;
    int getEffectiveStageCount() const;
    float processTopologySample(int channel, float inputSample);
    void updateAllCoefficients(float centreFrequency);

    static float bandwidthInOctavesForMode(FilterMode mode);
    static float qForBandwidth(float bandwidthInOctaves);
    static float snapToIsoCentreFrequency(float frequency, FilterMode mode);
    static const std::vector<float>& getIsoCentres(FilterMode mode);
    static Coefficients::Ptr makeBandPassCoefficients(double sampleRate, float centreFrequency, float q);
    static Coefficients::Ptr makeHighPassCoefficients(double sampleRate, float cutoffFrequency, float q);
    static Coefficients::Ptr makeLowPassCoefficients(double sampleRate, float cutoffFrequency, float q);
    static FilterTopology topologyFromIndex(int index);

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(OctaveFilterAudioProcessor)
};
