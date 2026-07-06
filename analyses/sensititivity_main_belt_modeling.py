"""Find sensitivity of asteroid orbits to modeling of main belt perturbers"""
from Code.simulations.estimation import Estimation
from Code.simulations.propagation import generate_reference_ephemeris_from_propagation
from Code.simulations.config import EstimationConfig
from Code.data.gaia_orbits import GaiaOrbits
from Code.data.gaia_astrometry import GaiaQuery
import multiprocessing

from simulations.config import DynamicsConfig


def do_estimation(args):
    """Main function to run estimation"""
    model_fidelity, mpc_number, gaia_query, reference = args

    estimation = Estimation(get_estimation_configuration(model_fidelity), mpc_number, gaia_query, reference)
    results = estimation.run_estimation()
    file_name = str(mpc_number) + '_' + str(model_fidelity)
    return results, file_name


def get_estimation_configuration(model_fidelity: int):
    """Generate estimation configuration for modeling fidelity choice"""
    return EstimationConfig(small_body_perturbations=model_fidelity)

def get_individual_query_objects(mpc_numbers: list):
    """Load the gaia archive and return querys per mpc number"""
    gaia_query = GaiaQuery()
    gaia_query.retrieve_data_locally(mpc_numbers, 'data/SsoObservation/gaia_astrometry_archive.parquet')

    query_objects = {mpc: gaia_query.copy_for_mpc(mpc) for mpc in mpc_numbers}

    return query_objects

def get_reference_ephemerides(mpc_numbers: list):
    """Load reference ephemerides for each mpc number"""
    gaia_orbits = GaiaOrbits()
    gaia_orbits.retrieve_data_locally('data/SsoSource/gaia_source.parquet', mpc_numbers)

    ref_ephemeris = {}
    for mpc in mpc_numbers:
        ref_epoch, ref_state = gaia_orbits.get_state_for_mpc(mpc)
        ref_ephemeris[mpc] = generate_reference_ephemeris_from_propagation(DynamicsConfig(relativistic_eom=1),
                                                                            mpc,
                                                                            ref_epoch,
                                                                            ref_state,)
    return ref_ephemeris



if __name__ == "__main__":

    num_cores = 10

    mpc_numbers = list(range(800, 900))
    query_objects = get_individual_query_objects(mpc_numbers)
    reference_eph = get_reference_ephemerides(mpc_numbers)

    tasks = []
    for mpc in mpc_numbers:
        for model_fidelity in [0,1,2,3]:
            tasks += [
                (model_fidelity, mpc, query_objects[mpc], reference_eph[mpc])
            ]
    print(len(tasks))

    with multiprocessing.Pool(processes=num_cores) as pool:

        for result in pool.imap_unordered(do_estimation, tasks):

            result[0].save(f'output/multiprocessing/{result[1]}')
#
