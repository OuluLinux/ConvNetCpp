#include "ToyGan.h"

// sample random normal dist
static double RandomNormal() {
	double x1, x2, rad, y1;
	do {
		x1 = 2 * Randomf() - 1;
		x2 = 2 * Randomf() - 1;
		rad = x1 * x1 + x2 * x2;
	}
	while (rad >= 1 || rad == 0);
	double c = sqrt(-2 * log(rad) / rad);
	return x1 * c;
}

static double Sigmoid(double x) {
	return 1.0 / (1.0 + exp(-x));
}

// 1bump gaussian
static const double Mu  = 0.5;
static const double Sigma = 0.1;

double Pdf1(double t) {
	double p = 1.0 / (Sigma * sqrt(2 * M_PI)) * exp(-(t - Mu) * (t - Mu) / (2 * Sigma * Sigma)) * 50;
	return p;
}

double Sample1() {
	return RandomNormal() * Sigma + Mu;
}

// 2bump gaussian
static const double Mu1 = 0.25;
static const double Sigma1 = 0.1;
static const double Mu2 = 0.75;
static const double Sigma2 = 0.1;

double Pdf2(double t) {
	double p1 = 1.0 / (Sigma * sqrt(2 * M_PI)) * exp(-(t - Mu1) * (t - Mu1) / (2 * Sigma1 * Sigma1)) * 50;
	double p2 = 1.0 / (Sigma * sqrt(2 * M_PI)) * exp(-(t - Mu2) * (t - Mu2) / (2 * Sigma2 * Sigma2)) * 50;
	double p = 0.5 * p1 + 0.5 * p2;
	return p;
}

double Sample2() {
	if (Randomf() < 0.5) {
		return RandomNormal() * Sigma1 + Mu1;
	} else {
		return RandomNormal() * Sigma2 + Mu2;
	}
}

void ToyNet::Init(int nh, double wscale) {
	this->nh = nh;
	this->wscale = wscale;

	// initialize parameters
	param.b2 = 0;
	grad_param.b2 = 0.5;

	for (int i = 0; i < nh; i++) {
		double c = (double)i / nh;
		double w = 14.7; // 10 * atanh(0.9)
		double b = -w * c;
		if (Randomf() < 0.5) {
			w = -w;
		}
		param.w1.Add(w);
		param.b1.Add(b);
		param.w2.Add((Randomf() - 0.5) * wscale);
		grad_param.w1.Add(0);
		grad_param.b1.Add(0);
		grad_param.w2.Add(0);
	}

	hcache.SetCount(nh, 0);
}

double ToyNet::Forward(double t) {
	double x = param.b2;
	for (int i = 0; i < nh; i++) {
		double h = tanh(param.w1[i] * t + param.b1[i]);
		hcache[i] = h; // store for backward pass
		x += param.w2[i] * h;
	}
	this->t = t;
	return x;
}

double ToyNet::Backward(double dx) {
	grad_param.b2 += dx;
	double dt = 0;
	for (int i = 0; i < nh; i++) {
		double h = hcache[i];
		grad_param.w2[i] += h * dx;
		double dh = param.w2[i] * dx;
		double ds = 1.0 - h * h; // backprop through tanh
		ds *= dh;
		grad_param.b1[i] += ds;
		grad_param.w1[i] += this->t * ds;
		dt += param.w1[i] * ds;
	}
	return dt;
}

void ToyNet::Update() {
	// dont learn 1st layer. 1D is finicky, lets just fix it
	auto& p = param.w2;
	auto& g = grad_param.w2;
	for (int i = 0; i < nh; i++) {
		p[i] += -lr * (g[i] + reg * p[i]);
		g[i] = 0;
	}
	param.b2 += -lr * grad_param.b2;
	grad_param.b2 = 0;
}

ToyGan::ToyGan() {
	pdf = Pdf1;
	sample = Sample1;
	gen.Init(30, 0.5);
	disc.Init(30, 0.5);

	Title("1D toy GAN (click to switch distribution)");
	SetRect(0, 0, 400, 360);

	Thread::Start(THISBACK(Trainer));
}

void ToyGan::Trainer() {
	stopped = false;
	running = true;

	TimeStop ts;
	while (!Thread::IsShutdownThreads() && running) {
		Step();

		if (ts.Elapsed() >= 1000 / 60) {
			PostCallback(THISBACK(Refresh0));
			ts.Reset();
		}
	}

	stopped = true;
}

// do a single training step
void ToyGan::Step() {
	// forward and backward a generated (negative) example
	for (int k = 0; k < 5; k++) {
		double t = Randomf();
		double xgen = gen.Forward(t);
		double sgen = disc.Forward(xgen);
		double dsgen = Sigmoid(sgen);
		disc.Backward(dsgen);

		// forward and backward a real (positive) example
		double xdata = sample();
		double sdata = disc.Forward(xdata);
		double dsdata = Sigmoid(sdata) - 1;
		disc.Backward(dsdata);
		disc.Update();
	}
	// backward the generator
	double t = Randomf();
	double xgen = gen.Forward(t);
	double sgen = disc.Forward(xgen);
	double dsgen = Sigmoid(sgen);
	double dxgen = disc.Backward(dsgen);
	double dt = gen.Backward(-dxgen);
	gen.Update();
}

void ToyGan::Paint(Draw& w) {
	Size sz = GetSize();
	ImageDraw id(sz);

	id.DrawRect(sz, White);

	id.DrawLine(orix0, orih, orix1, orih, 2, Black);
	id.DrawLine(orix0, transh, orix1, transh, 2, Black);

	// draw the true distribution
	double t = 0;
	double prevp = 0;
	while (t <= 1) {
		double p = pdf(t);
		if (t > 0) {
			id.DrawLine(
				(t - dt) * (orix1 - orix0) + orix0,
				transh - prevp,
				t * (orix1 - orix0) + orix0,
				transh - p,
				2,
				Blue);
		}
		prevp = p;
		t += dt;
	}

	// draw the discriminator
	t = 0;
	prevp = 0;
	while (t <= 1) {
		double p = disc.Forward(t);
		p = Sigmoid(p) * 50; // Sigmoid
		if (t > 0) {
			id.DrawLine(
				(t - dt) * (orix1 - orix0) + orix0,
				transh - prevp,
				t * (orix1 - orix0) + orix0,
				transh - p,
				2,
				Green);
		}

		prevp = p;
		t += dt;
	}

	// draw the generating distribution arrows
	t = 0;
	while (t <= 1) {
		double x = gen.Forward(t);

		id.DrawLine(
			t * (orix1 - orix0) + orix0,
			orih,
			x * (orix1 - orix0) + orix0,
			transh,
			2,
			Red);

		t += dt;
	}

	w.DrawImage(0, 0, id);
}