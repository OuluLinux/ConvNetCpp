#ifndef _GANGALLERY_ToyGan_h
#define _GANGALLERY_ToyGan_h

#include <CtrlLib/CtrlLib.h>

using namespace Upp;

double Pdf1(double t);
double Pdf2(double t);
double Sample1();
double Sample2();

// Hand-rolled two-layer GAN over 1D distributions: the generator maps a
// uniform latent to a bump, the discriminator scores samples. Everything is
// implemented by hand (no ConvNet layers), in the spirit of the classic
// toy GAN demos.
class ToyNet {
	struct Data {
		Vector<double> w1, b1, w2;
		double b2;
	};

public:
	void Init(int nh, double wscale);

	int nh = 0; // number of hidden units
	double t = 0.0;
	double wscale = 0.0;
	double lr = 0.00001;
	double reg = 0.00001;

	Data param, grad_param;
	Vector<double> hcache;

	double Forward(double t);
	double Backward(double dx);
	void Update();
};

class ToyGan : public TopWindow {
	double (*pdf)(double);
	double (*sample)();

	ToyNet gen, disc;

	// various vis hyperparams
	int orih = 350;
	int orix0 = 10;
	int orix1 = 390;
	int transh = 250;

	// various learning hyperparams
	double dt = 0.02;

	bool running = false, stopped = true;

public:
	typedef ToyGan CLASSNAME;

	ToyGan();
	~ToyGan() {running = false; while (!stopped) Sleep(100);}

	void Trainer();
	void Step();

	virtual void Paint(Draw& w);
	virtual void LeftDown(Point p, dword keyflags) {
		if (pdf == Pdf1) {
			pdf = Pdf2;
			sample = Sample2;
		} else {
			pdf = Pdf1;
			sample = Sample1;
		}
	}

	void Refresh0() {Refresh();}
};

#endif