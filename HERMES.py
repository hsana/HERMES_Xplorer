from astropy.io import fits
import numpy as np
import pandas as pd

HERMESoverview_filename = '/STER/mercator/hermes/HermesFullDataOverview.tsv'
try:
    HERMESoverview = pd.read_csv(HERMESoverview_filename, sep='\t', skiprows=2, names=['unseq', 'prog_id', 'obsmode', 'bvcor', 'observer', 'object', 'ra', 'dec', 'bjd', 'exptime', 'pmtotal', 'date-avg', 'airmass', 'filename'])
except:
    print(f"Error: Could not read the HERMES overview file at {HERMESoverview_filename}. Please check the file path and format.")
    HERMESoverview = pd.DataFrame()  # Return an empty DataFrame in case of error. This will happen if I have no access to the STER directory

'''
Reads a HERMES FITS file and extracts the wavelengths, spectra, flux error, and Barycentric Julian Date (BJD) of the observation.

Input:
filename: str
    The path to the HERMES FITS file.
Output: list
    A list containing:
    - wavelengths: np.ndarray
        The wavelengths in Angstroms.
    - spectra: np.ndarray
        The flux values of the spectra.
    - flux_err: None
        Placeholder for flux error, currently not used.
    - bjd: float
        The Barycentric Julian Date of the observation.
'''

def read_HERMES_fits(filename):
    file = fits.open(filename)
    header = file[0].header
    print(header)
    object = header.get('OBJECT')  # Object name
    crval1 = header.get('CRVAL1')  # Starting value of the wavelength or log(λ)
    cdelt1 = header.get('CDELT1')  # Step size
    bjd = header.get('BJD')  
    spectra = file[0].data
    flux_err = None
    num_points = len(spectra)  # Total points in spectra
    wavelengths = crval1 + np.arange(num_points) * cdelt1  # Guaranteed step size # Convert wavelengths in log(λ) to λ
    wavelengths = np.exp(wavelengths)
    file.close()
    return [wavelengths, spectra, flux_err, bjd]

'''
Returns a dataframe of observations for a given program ID.

Input:
prog_id: str
    The program ID for which to retrieve observations.
Output: pd.DataFrame
    A dataframe containing the observations for the specified program ID, including the paths to the reduced files ['reduced_filename'].
'''

def get_observation_from_program(prog_id):
    obs = HERMESoverview[HERMESoverview['prog_id'] == prog_id]
    obs = get_reducedfile(obs)
    return obs


'''
Returns a dataframe with an additional column with the paths to the reduced files for each observation.

Input:
df: pd.DataFrame
    A dataframe containing observations with a 'filename' column.
extension: str
    The file extension for the reduced files, default is '_HRF_OBJ_ext_CosmicsRemoved_log_merged_cf.fits'.
Output: pd.DataFrame
    A dataframe with an additional column 'reduced_filename' containing the paths to the reduced files
    for each observation.
'''

def get_reducedfile(df, extension='_HRF_OBJ_ext_CosmicsRemoved_log_merged_cf.fits'):
    filenames = df['filename'].tolist()
    unseqs = df['unseq'].tolist()
    reduced_filenames = []
    for filename, unseq in zip(filenames, unseqs):
        if unseq < 1000000:
            red_file = filename.split('/raw')[0] + '/reduced/00' + str(unseq) + extension
        else:
            red_file = filename.split('/raw')[0] + '/reduced/0' + str(unseq) + extension
        reduced_filenames.append(red_file)
    
    df['reduced_filename'] = reduced_filenames
    return df