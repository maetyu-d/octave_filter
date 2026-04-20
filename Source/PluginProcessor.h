#pragma once

#include <array>
#include <atomic>
#include <mutex>
#include <utility>
#include <vector>

#include <JuceHeader.h>

class OctaveFilterAudioProcessor final : public juce::AudioProcessor
{
public:
    OctaveFilterAudioProcessor();
    ~OctaveFilterAudioProcessor() override;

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
    uint64_t getResponseRevision() const;

private:
    using Filter = juce::dsp::IIR::Filter<float>;
    using Coefficients = juce::dsp::IIR::Coefficients<float>;
    using FIRFilter = juce::dsp::FIR::Filter<float>;
    using FIRCoefficients = juce::dsp::FIR::Coefficients<float>;

    enum class FilterMode
    {
        octave = 0,
        thirdOctave = 1
    };

    enum class FilterTopology
    {
        constantQ = 0,
        butterworth = 1,
        linkwitzRiley = 2,
        surgicalIso = 3
    };

    static constexpr size_t maxChannels = 2;
    static constexpr size_t maxStages = 8;

    struct FilterBank
    {
        std::array<Filter, maxStages> highPassA {};
        std::array<Filter, maxStages> highPassB {};
        std::array<Filter, maxStages> lowPassA {};
        std::array<Filter, maxStages> lowPassB {};
        std::array<Filter, maxStages> bandPassA {};
        std::array<Filter, maxStages> bandPassB {};
        bool iirAIsActive = true;
        FIRFilter linearPhaseA;
        FIRFilter linearPhaseB;
        bool linearPhaseAIsActive = true;
    };

    struct SurgicalDesignRequest
    {
        float centreFrequency = 1000.0f;
        float lowerCutoffFrequency = 707.1f;
        float upperCutoffFrequency = 1414.2f;
        int tapCount = 1023;
        uint64_t version = 0;
    };

    class SurgicalDesignerThread final : private juce::Thread
    {
    public:
        explicit SurgicalDesignerThread(OctaveFilterAudioProcessor& ownerProcessor);
        ~SurgicalDesignerThread() override;

        void requestDesign(SurgicalDesignRequest request);

    private:
        OctaveFilterAudioProcessor& owner;
        std::mutex requestMutex;
        SurgicalDesignRequest latestRequest;
        bool hasPendingRequest = false;

        void run() override;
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
    int surgicalPrecisionIndex = 1;
    uint64_t currentSurgicalDesignVersion = 0;
    float configuredFrequencyHz = -1.0f;
    float configuredLowerCutoffHz = -1.0f;
    float configuredUpperCutoffHz = -1.0f;
    int configuredFIRTapCount = 1023;
    bool iirFilterReady = false;
    bool surgicalFilterReady = false;
    std::atomic<uint64_t> responseRevision { 1 };

    std::atomic<bool> surgicalSwapPending { false };
    std::mutex surgicalResultMutex;
    typename FIRCoefficients::Ptr pendingSurgicalCoefficients;
    uint64_t pendingSurgicalVersion = 0;
    int pendingSurgicalTapCount = 0;
    mutable std::mutex activeSurgicalMutex;
    typename FIRCoefficients::Ptr activeSurgicalCoefficients;
    float iirCrossfade = 1.0f;
    float iirCrossfadeStep = 1.0f;
    float surgicalCrossfade = 1.0f;
    float surgicalCrossfadeStep = 1.0f;
    SurgicalDesignerThread surgicalDesigner;

    void syncSmoothersImmediately();
    void updateSmoothers();
    void updateFilterConfiguration(bool forceReset = false);
    void resetFilters();
    float getEffectiveFrequencyHz(float rawFrequency) const;
    std::pair<float, float> getBandEdges(float centreFrequency) const;
    int getEffectiveStageCount() const;
    int getEffectiveFIRTapCount() const;
    float processTopologySample(int channel, float inputSample);
    void updateAllCoefficients(float centreFrequency);
    void publishPendingSurgicalCoefficients();
    void queueSurgicalDesign(float centreFrequency, float lowerCutoffFrequency, float upperCutoffFrequency);
    void acceptDesignedSurgicalCoefficients(typename FIRCoefficients::Ptr coefficients, uint64_t version, int tapCount);

    static float bandwidthInOctavesForMode(FilterMode mode);
    static float qForBandwidth(float bandwidthInOctaves);
    static float snapToIsoCentreFrequency(float frequency, FilterMode mode);
    static const std::vector<float>& getIsoCentres(FilterMode mode);
    static typename FIRCoefficients::Ptr makeLinearPhaseBandPassCoefficients(double sampleRate,
                                                                             float lowerCutoffFrequency,
                                                                             float upperCutoffFrequency,
                                                                             float centreFrequency,
                                                                             int tapCount);
    static Coefficients::Ptr makeBandPassCoefficients(double sampleRate, float centreFrequency, float q);
    static Coefficients::Ptr makeHighPassCoefficients(double sampleRate, float cutoffFrequency, float q);
    static Coefficients::Ptr makeLowPassCoefficients(double sampleRate, float cutoffFrequency, float q);
    static FilterTopology topologyFromIndex(int index);

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(OctaveFilterAudioProcessor)
};
