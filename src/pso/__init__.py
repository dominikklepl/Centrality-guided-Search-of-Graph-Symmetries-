"""
Module initialization for Particle Swarm Optimization package.

This package provides PSO-based algorithms for finding graph symmetries.
"""

from .pso import ParticleSwarmOptimizer, optimize_multiple_runs

__all__ = ['ParticleSwarmOptimizer', 'optimize_multiple_runs']
