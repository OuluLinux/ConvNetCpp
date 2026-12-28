#ifndef _GANGALLERY_GanLayers_h
#define _GANGALLERY_GanLayers_h

#include <Core/Core.h>
#include <ConvNet/ConvNet.h>

using namespace Upp;
using namespace ConvNet;

// Common interface for the GAN variants hosted by ConvGanWindow.
class GanLayerBase {
public:
	virtual ~GanLayerBase() {}
	virtual void Init(int stride) = 0;
	virtual void Train() = 0;
	virtual Session& GetDiscriminator() = 0;
	virtual Session& GetGenerator() = 0;
	virtual double PickAverageDiscriminatorCost() = 0;
	virtual double PickAverageGeneratorCost() = 0;
};

// Plain adversarial net (Goodfellow 2014): fc discriminator and generator on
// MNIST-sized volumes, BCE-style targets with label smoothing.
class GANLayer : public GanLayerBase {
protected:
	Session disc, gen;
	ConvNet::OnlineAverage disc_cost_av, gen_cost_av;
	int input_width = 0, input_height = 0, input_depth = 0;
	int stride = 0;
public:
	GANLayer();
	void Init(int stride) override;
	void Train() override;
	void SampleInput();
	void SampleOutput();
	Volume& Generate(Volume& input);
	Session& GetDiscriminator() override {return disc;}
	Session& GetGenerator() override {return gen;}
	double PickAverageDiscriminatorCost() override {double d = disc_cost_av.mean; disc_cost_av.Clear(); return d;}
	double PickAverageGeneratorCost() override {double d = gen_cost_av.mean; gen_cost_av.Clear(); return d;}
};

// Conditional GAN (Mirza & Osindero 2014): class conditioning concatenated
// into the discriminator input and one-hot fed to the generator.
class ConditionalGANLayer : public GanLayerBase {
protected:
	Session disc, gen;
	ConvNet::OnlineAverage disc_cost_av, gen_cost_av;
	int input_width = 0, input_height = 0, input_depth = 0;
	int stride = 0;
	int num_classes = 10;
	int noise_size = 100;
public:
	ConditionalGANLayer();
	void Init(int stride) override;
	void Train() override;
	void SampleInput();
	void SampleOutput();
	Volume& Generate(Volume& noise_input, int condition_label);
	Session& GetDiscriminator() override {return disc;}
	Session& GetGenerator() override {return gen;}
	double PickAverageDiscriminatorCost() override {double d = disc_cost_av.mean; disc_cost_av.Clear(); return d;}
	double PickAverageGeneratorCost() override {double d = gen_cost_av.mean; gen_cost_av.Clear(); return d;}
};

#endif