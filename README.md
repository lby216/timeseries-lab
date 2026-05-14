# Timeseries Lab

Interactive, dependency-free AR / MA / ARMA / ARIMA learning page for DATA 461.

## What It Does

- Simulates AR, MA, ARMA, and ARIMA processes.
- Lets you adjust orders, coefficients, noise scale, seed, sample length, and forecast horizon.
- Draws sample paths, ACF, PACF approximation, psi weights, and ARIMA differencing views.
- Includes presets inspired by course examples:
  - AR(1), `phi = 0.9`
  - AR(1), `phi = -0.9`
  - AR(2), `phi1 = 1.5`, `phi2 = -0.75`
  - MA(1), `theta = 0.5`
  - ARMA(1,1)
  - Random walk / ARIMA(0,1,0)

## Run Locally

Open `index.html` in a browser.

No `npm install`, build step, or internet connection is required.

## GitHub Pages

Suggested repository:

```text
https://github.com/lby216/timeseries-lab
```

After creating that repository on GitHub, push these files to the default branch and enable GitHub Pages from the repository root.

## Notes

This page prioritizes intuition and interactive learning. It is not intended to replace formal model fitting software.
