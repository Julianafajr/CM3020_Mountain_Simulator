"""
Creature Viewer - Visualize Evolved Creatures
===============================================
This script loads and displays evolved creatures in the mountain environment.
Useful for demonstrating the results of evolution experiments.

Author: [Student Name]
Course: CM3020 Artificial Intelligence
Assignment: Mid-term Coursework Part B

Usage:
    python view_creature.py --dna path/to/creature.csv
    python view_creature.py --random  # View a random creature
"""

import pybullet as p
import pybullet_data
import time
import os
import argparse
import math

import genome
import creature


def load_creature_from_csv(csv_file):
    """Load a creature from a saved DNA CSV file."""
    dna = genome.Genome.from_csv(csv_file)
    cr = creature.Creature(gene_count=len(dna))
    cr.update_dna(dna)
    return cr


def setup_environment(physics_client, arena_size=20):
    """Set up the mountain environment for visualization."""
    pid = physics_client
    
    p.setGravity(0, 0, -10, physicsClientId=pid)
    
    # Floor
    wall_thickness = 0.5
    floor_collision = p.createCollisionShape(
        shapeType=p.GEOM_BOX,
        halfExtents=[arena_size/2, arena_size/2, wall_thickness],
        physicsClientId=pid
    )
    floor_visual = p.createVisualShape(
        shapeType=p.GEOM_BOX,
        halfExtents=[arena_size/2, arena_size/2, wall_thickness],
        rgbaColor=[0.9, 0.8, 0.6, 1],
        physicsClientId=pid
    )
    p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=floor_collision,
        baseVisualShapeIndex=floor_visual,
        basePosition=[0, 0, -wall_thickness],
        physicsClientId=pid
    )
    
    # Walls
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
    
    # Load mountain
    script_dir = os.path.dirname(os.path.abspath(__file__))
    shapes_path = os.path.join(script_dir, 'shapes')
    p.setAdditionalSearchPath(shapes_path, physicsClientId=pid)
    
    mountain_position = (0, 0, -1)
    mountain_orientation = p.getQuaternionFromEuler((0, 0, 0))
    mountain = p.loadURDF(
        "gaussian_pyramid.urdf",
        mountain_position,
        mountain_orientation,
        useFixedBase=1,
        physicsClientId=pid
    )
    
    return mountain


def view_creature(cr, duration=30, start_pos=None):
    """
    View a creature in the mountain environment.
    
    Args:
        cr: Creature object to display
        duration: How long to run the simulation (seconds)
        start_pos: Starting position [x, y, z]
    """
    # Connect to GUI
    pid = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    
    # Setup environment
    setup_environment(pid)
    
    # Save creature to URDF
    script_dir = os.path.dirname(os.path.abspath(__file__))
    urdf_file = os.path.join(script_dir, 'viewer_temp.urdf')
    with open(urdf_file, 'w') as f:
        f.write(cr.to_xml())
    
    # Load creature
    if start_pos is None:
        start_pos = [7, 0, 3]  # Start at edge of arena
    
    cid = p.loadURDF(urdf_file, physicsClientId=pid)
    p.resetBasePositionAndOrientation(cid, start_pos, [0, 0, 0, 1], physicsClientId=pid)
    
    # Set up camera
    p.resetDebugVisualizerCamera(
        cameraDistance=15,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0, 0, 2],
        physicsClientId=pid
    )
    
    # Initialize tracking
    cr.start_position = None
    cr.last_position = None
    cr.max_height = 0
    
    print("\n" + "="*50)
    print("CREATURE VIEWER")
    print("="*50)
    print(f"Number of links: {len(cr.get_expanded_links())}")
    print(f"Starting position: {start_pos}")
    print("="*50)
    print("\nPress Ctrl+C to exit early\n")
    
    # Run simulation
    p.setRealTimeSimulation(1, physicsClientId=pid)
    
    start_time = time.time()
    step = 0
    
    try:
        while time.time() - start_time < duration:
            # Update motors
            if step % 24 == 0:
                for jid in range(p.getNumJoints(cid, physicsClientId=pid)):
                    m = cr.get_motors()[jid]
                    p.setJointMotorControl2(
                        cid, jid,
                        controlMode=p.VELOCITY_CONTROL,
                        targetVelocity=m.get_output(),
                        force=5,
                        physicsClientId=pid
                    )
            
            # Get position
            pos, _ = p.getBasePositionAndOrientation(cid, physicsClientId=pid)
            cr.update_position(pos)
            
            if pos[2] > cr.max_height:
                cr.max_height = pos[2]
            
            # Print status every second
            elapsed = time.time() - start_time
            if step % 240 == 0:
                print(f"Time: {elapsed:5.1f}s | Position: ({pos[0]:6.2f}, {pos[1]:6.2f}, {pos[2]:6.2f}) | "
                      f"Max Height: {cr.max_height:.2f}")
            
            step += 1
            time.sleep(1/240)
            
    except KeyboardInterrupt:
        print("\n\nViewer interrupted by user")
    
    # Final stats
    print("\n" + "="*50)
    print("FINAL STATISTICS")
    print("="*50)
    if cr.last_position:
        print(f"Final position: ({cr.last_position[0]:.2f}, {cr.last_position[1]:.2f}, {cr.last_position[2]:.2f})")
    print(f"Maximum height achieved: {cr.max_height:.2f}")
    if cr.start_position and cr.last_position:
        import numpy as np
        dist = np.linalg.norm(np.array(cr.start_position) - np.array(cr.last_position))
        print(f"Distance traveled: {dist:.2f}")
    print("="*50)
    
    input("\nPress Enter to close viewer...")
    p.disconnect(pid)


def view_multiple_creatures(csv_files, duration=15):
    """
    View multiple creatures sequentially.
    
    Args:
        csv_files: List of paths to creature CSV files
        duration: Duration to view each creature
    """
    for i, csv_file in enumerate(csv_files):
        print(f"\n\n{'#'*60}")
        print(f"# Viewing creature {i+1}/{len(csv_files)}: {os.path.basename(csv_file)}")
        print(f"{'#'*60}")
        
        cr = load_creature_from_csv(csv_file)
        view_creature(cr, duration=duration)


def view_random_creature(gene_count=4, duration=30):
    """View a randomly generated creature."""
    print("\nGenerating random creature...")
    cr = creature.Creature(gene_count=gene_count)
    cr.max_height = 0
    cr.positions_history = []
    view_creature(cr, duration=duration)


def main():
    parser = argparse.ArgumentParser(description='View Evolved Creatures')
    parser.add_argument('--dna', type=str, help='Path to creature DNA CSV file')
    parser.add_argument('--random', action='store_true', help='View a random creature')
    parser.add_argument('--genes', type=int, default=4, help='Gene count for random creature')
    parser.add_argument('--duration', type=int, default=30, help='View duration in seconds')
    parser.add_argument('--start_x', type=float, default=7, help='Starting X position')
    parser.add_argument('--start_y', type=float, default=0, help='Starting Y position')
    parser.add_argument('--start_z', type=float, default=3, help='Starting Z position')
    
    args = parser.parse_args()
    
    start_pos = [args.start_x, args.start_y, args.start_z]
    
    if args.dna:
        if not os.path.exists(args.dna):
            print(f"Error: File not found: {args.dna}")
            return
        cr = load_creature_from_csv(args.dna)
        cr.max_height = 0
        cr.positions_history = []
        view_creature(cr, duration=args.duration, start_pos=start_pos)
    elif args.random:
        view_random_creature(gene_count=args.genes, duration=args.duration)
    else:
        print("Usage:")
        print("  python view_creature.py --dna path/to/creature.csv")
        print("  python view_creature.py --random --genes 5")
        print("\nViewing a random creature by default...")
        view_random_creature(gene_count=4, duration=args.duration)


if __name__ == "__main__":
    main()

