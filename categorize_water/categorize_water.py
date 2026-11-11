import numpy as np
import argparse
from scipy.spatial import cKDTree
from pdb_input_processing import read_pdb, parse_coords

# water residues and the oxygen names they use
WATER_RESIDUES = {'HOH', 'CAV'}
WATER_OXYGENS = {'O', 'OW', 'OH2'}

parser = argparse.ArgumentParser(
        prog='categorize_water.py',
        description='script that separates water molecules into \
                surface and internal water and output them as pdbs',
        )
parser.add_argument('-f', '--filename')
parser.add_argument('-s', '--surface_file')
parser.add_argument('-o', '--output_filename')
parser.add_argument('-r', '--include_radius', type=float)


def read_surface_points(surface_file: str):
    """
    function that reads the surface points xyz and normal vectors from file
    ----------------------------------------------------------------------------
    surface_file: str
    Path to the msms surface vertex file
    ----------------------------------------------------------------------------

    Returns:
    surface_points: N x 6 ndarray
    """
    # read in the vertex file
    surface = open(surface_file)
    # skip comments
    surface_points = [line.split()[0:6] for line in surface.readlines()[3:]]
    surface_points = np.array(surface_points).astype(float)

    return surface_points


def get_water_data(atom_info):
    """
    function that reads the atoms xyz of water oxygens from file
    ----------------------------------------------------------------------------
    atom_info: list that contains all pdb data
    ----------------------------------------------------------------------------

    Returns:
    water_data: list that contains all water data
    """
    water_data = []
    for line in atom_info:
        atom_type = line[12:16].strip()
        res_type = line[17:20].strip()
        if res_type in WATER_RESIDUES and atom_type in WATER_OXYGENS:
            water_data.append(line)

    return water_data


def is_on_surface(water_coords, surface_points, radius=3):
    """
    function that checks if water oxygens are near and on the surface
    ----------------------------------------------------------------------------
    water_coords: N x 3 array
    array that contains all xyz of water oxygens

    surface_points: M x 6 array
    array that contains all xyz and normal vectors of the surface points

    radius: float
    include radius of water oxygens from the surface points
    ----------------------------------------------------------------------------

    Returns:
    N boolean array, True where the water oxygen is within radius of any
    surface point
    """
    # the nearest surface point decides, so one KD tree query per water
    # replaces checking every surface point
    tree = cKDTree(surface_points[:, 0:3])
    dist, _ = tree.query(water_coords, distance_upper_bound=radius)

    return dist <= radius


def get_surface_and_internal_water(water_data, surface_points, radius=3):
    """
    function that outputs surface and internal water oxygen data
    ----------------------------------------------------------------------------
    water_data: 
    list that contains all water pdb data

    surface_points: N x 6 array
    surface points and normal vectors

    radius: float
    search radius around surface points

    ----------------------------------------------------------------------------

    Returns:
    surface_water: xyz for surface water
    internal_water: xyz for internal_water
    """
    water_xyz = np.array([parse_coords(w) for w in water_data]).reshape(-1, 3)
    on_surface = is_on_surface(water_xyz, surface_points, radius)
    surface_water = [w for w, s in zip(water_data, on_surface) if s]
    internal_water = [w for w, s in zip(water_data, on_surface) if not s]

    return surface_water, internal_water


def write_water_to_pdb(water_data, output_filename):
    """
    write water data to pdb file
    ----------------------------------------------------------------------------
    water_data:
    list that contains water pdb data

    output_filename: str
    output path for pdb file
    ----------------------------------------------------------------------------
    Returns:
    None
    """
    with open(output_filename, 'w') as pdb:
        pdb.writelines(water_data)

    pass


if __name__ == "__main__":
    args = parser.parse_args()
    print(args.filename)
    print(args.surface_file)
    print(args.output_filename)
    if not args.include_radius:
        args.include_radius = 3
    print(f"include radius from the surface is {args.include_radius} A")
    atom_info = read_pdb(args.filename)
    surface_points = read_surface_points(args.surface_file)
    water_data = get_water_data(atom_info)
    surface_water_data, internal_water_data = get_surface_and_internal_water(
            water_data,
            surface_points,
            args.include_radius
            )
    write_water_to_pdb(surface_water_data,
                       args.output_filename + "_surface.pdb")
    write_water_to_pdb(internal_water_data,
                       args.output_filename + "_internal.pdb")
    pass
