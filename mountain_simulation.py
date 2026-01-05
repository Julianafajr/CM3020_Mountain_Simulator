"""
Mountain Climbing Simulation Module
===================================
This module extends the base simulation to use a mountain environment
for evolving creatures that can climb.

Author: [Student Name]
Course: CM3020 Artificial Intelligence
"""

import pybullet as p
import pybullet_data
import os
import math
from multiprocessing import Pool


class MountainSimulation:
    """
    A simulation environment with a mountain for testing creature climbing ability.
    Uses PyBullet physics engine to simulate creature movement on a Gaussian mountain.
    """
    
    def __init__(self, sim_id=0, gui=False):
        """
        Initialize the mountain simulation.
        
        Args:
            sim_id: Unique identifier for this simulation instance (for parallel processing)
            gui: Whether to show the graphical interface (False for headless/faster simulation)
        """
        if gui:
            self.physicsClientId = p.connect(p.GUI)
        else:
            self.physicsClientId = p.connect(p.DIRECT)
        self.sim_id = sim_id
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.physicsClientId)
        
        # Get the directory where this script is located
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
    
    def setup_mountain_environment(self, arena_size=20, mountain_height=5):
        """
        Set up the mountain climbing arena with walls and a Gaussian mountain.
        
        Args:
            arena_size: Size of the arena (square)
            mountain_height: Height of the mountain peak
        """
        pid = self.physicsClientId
        
        # Set gravity
        p.setGravity(0, 0, -10, physicsClientId=pid)
        
        # Create floor
        wall_thickness = 0.5
        floor_collision = p.createCollisionShape(
            shapeType=p.GEOM_BOX, 
            halfExtents=[arena_size/2, arena_size/2, wall_thickness],
            physicsClientId=pid
        )
        floor_visual = p.createVisualShape(
            shapeType=p.GEOM_BOX, 
            halfExtents=[arena_size/2, arena_size/2, wall_thickness], 
            rgbaColor=[0.9, 0.8, 0.6, 1],  # Sandy color
            physicsClientId=pid
        )
        p.createMultiBody(
            baseMass=0, 
            baseCollisionShapeIndex=floor_collision, 
            baseVisualShapeIndex=floor_visual, 
            basePosition=[0, 0, -wall_thickness],
            physicsClientId=pid
        )
        
        # Create arena walls
        wall_height = 2
        wall_collision = p.createCollisionShape(
            shapeType=p.GEOM_BOX, 
            halfExtents=[arena_size/2, wall_thickness/2, wall_height/2],
            physicsClientId=pid
        )
        wall_visual = p.createVisualShape(
            shapeType=p.GEOM_BOX, 
            halfExtents=[arena_size/2, wall_thickness/2, wall_height/2], 
            rgbaColor=[0.5, 0.5, 0.5, 1],
            physicsClientId=pid
        )
        
        # Four walls
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=wall_collision, 
                         baseVisualShapeIndex=wall_visual, 
                         basePosition=[0, arena_size/2, wall_height/2], physicsClientId=pid)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=wall_collision, 
                         baseVisualShapeIndex=wall_visual, 
                         basePosition=[0, -arena_size/2, wall_height/2], physicsClientId=pid)
        
        wall_collision2 = p.createCollisionShape(
            shapeType=p.GEOM_BOX, 
            halfExtents=[wall_thickness/2, arena_size/2, wall_height/2],
            physicsClientId=pid
        )
        wall_visual2 = p.createVisualShape(
            shapeType=p.GEOM_BOX, 
            halfExtents=[wall_thickness/2, arena_size/2, wall_height/2], 
            rgbaColor=[0.5, 0.5, 0.5, 1],
            physicsClientId=pid
        )
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=wall_collision2, 
                         baseVisualShapeIndex=wall_visual2, 
                         basePosition=[arena_size/2, 0, wall_height/2], physicsClientId=pid)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=wall_collision2, 
                         baseVisualShapeIndex=wall_visual2, 
                         basePosition=[-arena_size/2, 0, wall_height/2], physicsClientId=pid)
        
        # Load the mountain
        mountain_position = (0, 0, -1)
        mountain_orientation = p.getQuaternionFromEuler((0, 0, 0))
        shapes_path = os.path.join(self.script_dir, 'shapes')
        p.setAdditionalSearchPath(shapes_path, physicsClientId=pid)
        
        mountain = p.loadURDF(
            "gaussian_pyramid.urdf", 
            mountain_position, 
            mountain_orientation, 
            useFixedBase=1,
            physicsClientId=pid
        )
        
        return mountain
    
    def run_creature(self, cr, iterations=2400, start_position=None):
        """
        Run a creature in the mountain environment and evaluate its climbing ability.
        
        Args:
            cr: Creature object to simulate
            iterations: Number of physics steps to run (at 240 fps, 2400 = 10 seconds)
            start_position: Starting position for the creature (default: edge of arena)
        
        Returns:
            The creature object with updated position data
        """
        pid = self.physicsClientId
        p.resetSimulation(physicsClientId=pid)
        p.setPhysicsEngineParameter(enableFileCaching=0, physicsClientId=pid)
        
        # Set up the mountain environment
        self.setup_mountain_environment()
        
        # Write creature to URDF file
        xml_file = os.path.join(self.script_dir, f'temp{self.sim_id}.urdf')
        xml_str = cr.to_xml()
        with open(xml_file, 'w') as f:
            f.write(xml_str)
        
        # Load creature into simulation
        cid = p.loadURDF(xml_file, physicsClientId=pid)
        
        # Position creature at edge of arena (to climb towards center)
        if start_position is None:
            # Start at edge of arena, slightly elevated
            start_position = [7, 0, 3]  # X=7 puts it near the edge
        
        p.resetBasePositionAndOrientation(
            cid, start_position, [0, 0, 0, 1], 
            physicsClientId=pid
        )
        
        # Reset creature tracking
        cr.start_position = None
        cr.last_position = None
        cr.max_height = 0
        cr.positions_history = []
        
        # Run simulation with error handling
        try:
            for step in range(iterations):
                p.stepSimulation(physicsClientId=pid)
                
                # Update motors every 24 steps
                if step % 24 == 0:
                    try:
                        self.update_motors(cid=cid, cr=cr)
                    except Exception:
                        pass  # Skip motor update if creature is invalid
                
                # Get current position
                try:
                    pos, orn = p.getBasePositionAndOrientation(cid, physicsClientId=pid)
                    cr.update_position(pos)
                    
                    # Track maximum height achieved
                    if pos[2] > cr.max_height:
                        cr.max_height = pos[2]
                    
                    # Store position history for analysis (every 100 steps)
                    if step % 100 == 0:
                        cr.positions_history.append(pos)
                except Exception:
                    # Creature fell apart or has invalid state
                    break
        except Exception as e:
            # Simulation failed - creature gets zero fitness
            cr.max_height = 0.0
            cr.last_position = (0, 0, 0)
        
        return cr
    
    def update_motors(self, cid, cr):
        """
        Update all motors on a creature based on their control waveforms.
        
        Args:
            cid: Creature ID in the physics engine
            cr: Creature object containing motor definitions
        """
        for jid in range(p.getNumJoints(cid, physicsClientId=self.physicsClientId)):
            m = cr.get_motors()[jid]
            p.setJointMotorControl2(
                cid, jid,
                controlMode=p.VELOCITY_CONTROL,
                targetVelocity=m.get_output(),
                force=5,
                physicsClientId=self.physicsClientId
            )
    
    def eval_population(self, pop, iterations=2400):
        """
        Evaluate all creatures in a population.
        
        Args:
            pop: Population object containing creatures
            iterations: Number of physics steps per creature
        """
        for cr in pop.creatures:
            self.run_creature(cr, iterations)


class ThreadedMountainSim:
    """
    Multi-threaded version of MountainSimulation for faster population evaluation.
    """
    
    def __init__(self, pool_size):
        """
        Initialize multiple simulation instances for parallel processing.
        
        Args:
            pool_size: Number of parallel simulation instances
        """
        self.sims = [MountainSimulation(i) for i in range(pool_size)]
    
    @staticmethod
    def static_run_creature(sim, cr, iterations):
        """Static method for multiprocessing pool."""
        sim.run_creature(cr, iterations)
        return cr
    
    def eval_population(self, pop, iterations=2400):
        """
        Evaluate population using multiple threads.
        
        Args:
            pop: Population object
            iterations: Physics steps per creature
        """
        pool_args = []
        start_ind = 0
        pool_size = len(self.sims)
        
        while start_ind < len(pop.creatures):
            this_pool_args = []
            for i in range(start_ind, start_ind + pool_size):
                if i == len(pop.creatures):
                    break
                sim_ind = i % len(self.sims)
                this_pool_args.append([
                    self.sims[sim_ind],
                    pop.creatures[i],
                    iterations
                ])
            pool_args.append(this_pool_args)
            start_ind = start_ind + pool_size
        
        new_creatures = []
        for pool_argset in pool_args:
            with Pool(pool_size) as p:
                creatures = p.starmap(ThreadedMountainSim.static_run_creature, pool_argset)
                new_creatures.extend(creatures)
        
        pop.creatures = new_creatures


def calculate_mountain_fitness(creature, mountain_peak=(0, 0, 5)):
    """
    Calculate fitness based on how close the creature got to the mountain peak.
    
    This fitness function considers:
    1. Maximum height achieved (primary factor)
    2. Proximity to the peak in XY plane (secondary factor)
    3. Stability bonus (not falling off)
    
    Args:
        creature: Creature object with position history
        mountain_peak: (x, y, z) coordinates of the mountain peak
    
    Returns:
        Fitness score (higher is better)
    """
    if creature.last_position is None:
        return 0.0
    
    # Primary: Maximum height achieved
    height_fitness = creature.max_height * 10  # Scale factor
    
    # Secondary: Proximity to peak center (XY distance)
    final_x, final_y, final_z = creature.last_position
    peak_x, peak_y, peak_z = mountain_peak
    
    xy_distance = math.sqrt((final_x - peak_x)**2 + (final_y - peak_y)**2)
    proximity_fitness = max(0, 10 - xy_distance)  # Bonus for being close to center
    
    # Penalty for falling below starting height
    if creature.max_height < 0.5:
        height_fitness *= 0.1  # Heavy penalty
    
    total_fitness = height_fitness + proximity_fitness
    
    return max(0, total_fitness)


if __name__ == "__main__":
    # Test the mountain simulation with a random creature
    import creature as cr_module
    
    print("Testing Mountain Simulation...")
    
    # Create a random creature
    test_creature = cr_module.Creature(gene_count=3)
    test_creature.max_height = 0
    test_creature.positions_history = []
    
    # Run simulation with GUI
    sim = MountainSimulation(gui=True)
    sim.run_creature(test_creature, iterations=2400)
    
    print(f"Max height achieved: {test_creature.max_height:.3f}")
    print(f"Final position: {test_creature.last_position}")
    print(f"Fitness: {calculate_mountain_fitness(test_creature):.3f}")
    
    input("Press Enter to exit...")

