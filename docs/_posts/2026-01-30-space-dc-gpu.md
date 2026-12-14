---
layout: post
title: "Building AI Data Centers in Space 01: GPU Cooling"
date: 2026-01-30
author: ZukSkyWalker
excerpt: "From first principles, a 700 W H100/H200 can be cooled in space with about 1.1–1.3 m² of effective radiator area, enabling decade-long lifetimes without active cooling."
---

> From first principles, a 700 W H100/H200 can be cooled in space with about 1.1–1.3 m² of effective radiator area, enabling decade-long lifetimes without active cooling.

---

Imagine running millions of the world’s most powerful GPUs at full throttle for decades—without massive cooling towers, without gigawatts of electricity wasted on fans and chillers, and without ever paying a power bill. That’s the radical promise of orbital data centers, an idea Elon has been championing for years. From first principles, the physics is surprisingly straightforward: space offers unlimited solar energy and a near-perfect heat sink—the 3 Kelvin cosmic background.



## The Fundamental Limit: Radiative Heat Transfer in Vacuum

In space, there is no air or liquid to carry heat away. Conduction and convection simply don’t exist. The only way to reject heat is thermal radiation—blackbody emission described by the Stefan-Boltzmann law:

$$P = \epsilon \sigma A (T^4 - T_0^4)$$

where:
- $P$ is the radiated power (watts)
- $\epsilon$ is the surface emissivity (≈0.9–0.95 with good coatings)
- $\sigma = 5.670 \times 10^{-8}\ \mathrm{W\,m^{-2}\,K^{-4}}$ (Stefan-Boltzmann constant)
- $A$ is the effective radiating surface area (m²)
- $T$ is the absolute temperature of the radiator (K)

In deep space, the background temperature is $T_0$ ~3 K, so incoming radiation is negligible. Nearly all emitted power is lost to the universe.

A modern high-end GPU like the H100 or H200 SXM consumes up to **700 W at full load**, and virtually 100% of that electrical power becomes heat. To maintain a safe, long-life operating temperature, we must provide enough radiating area $A$ so that the equilibrium temperature $T$ stays low.

## How Much Radiator Area Do We Actually Need?

Let’s calculate exactly what it takes to keep a 700 W GPU cool.

### Target: 60°C (333 K) – Safe and reliable
- Radiative capability at 333 K (ε = 0.9): ≈ 627.5 W/m²
- Required effective area:  
  $A = 700 / 627.5 \approx 1.116\,\mathrm{m^2}$

### Target: 50°C (323 K) – Optimal for extreme longevity
- Radiative capability at 323 K (ε = 0.9): ≈ 555.4 W/m²
- Required effective area:  
  $A = 700 / 555.4 \approx 1.261\,\mathrm{m^2}$

These are **effective** radiating areas. In practice, deployable radiators are double-sided (both faces emit to space), so the physical panel size is roughly half—around **0.6–0.65 m² per GPU**. That’s comparable to a medium-sized solar panel, easily foldable and deployable on a satellite.

## Why Lower Temperature Dramatically Extends GPU Lifespan

Semiconductor reliability follows the Arrhenius equation:

$$\lambda(T) = \lambda_0 \exp\!\left(-\frac{E_a}{k_B T}\right)$$

and the acceleration factor between two temperatures is:

$$AF = \frac{\lambda(T_2)}{\lambda(T_1)} = \exp\!\left(\frac{E_a}{k_B}\left(\frac{1}{T_1} - \frac{1}{T_2}\right)\right)$$

where $\lambda$ is failure rate, $E_a$ is activation energy, and $k_B$ is Boltzmann’s constant. This yields the rule of thumb that failure rates roughly double for every 10°C increase in temperature. From first principles, lower thermal stress reduces electromigration, dielectric breakdown, and solder joint fatigue.

- Typical Earth data centers (liquid-cooled): 65–75°C → expected full-load lifespan **3–5 years**
- 60°C: roughly doubles lifespan → **8–12 years**
- 50°C: doubles again → **16–25+ years**

Running at 50°C in space could give a single H100 or H200 a service life of two decades or more—far longer than the typical 3–5 year refresh cycle on Earth. This alone changes the economics of orbital compute.

## H100 vs H200: Same Cooling Challenge, Better Performance

The H200 is essentially an enhanced H100 with 141 GB HBM3e memory and 43% higher bandwidth, but crucially, **identical 700 W TDP**. The heat dissipation requirements are therefore the same. Every calculation above applies equally to both GPUs.

Where the H200 shines is performance per watt in memory-bound workloads (large language model inference, long-context training), delivering up to 1.9× higher throughput on the exact same thermal budget. In space, that means more AI compute for the same radiator area and solar panel size.

## Engineering the Cold: Practical Design Implications

From first principles, the system is elegant:
1. Capture heat at the GPU via high-efficiency heat pipes or loop heat pipes.
2. Transport it to large deployable radiators coated for high emissivity.
3. Orient the radiators away from the Sun and Earth to minimize absorbed heat.
4. Use multi-layer insulation (MLI) blankets to shield everything else.

No moving parts, no pumps, no refrigerant—just passive transfer and radiation. Solar arrays provide abundant power; the cold of space does the rest.

## The Bigger Picture

When launch costs drop below \$100/kg (Starship’s target), and when radiator area is the primary constraint rather than electricity or cooling infrastructure, the economics flip. Earth-bound data centers spend enormous capital and energy fighting heat; orbital ones simply radiate it away into the infinite heat sink of space.
