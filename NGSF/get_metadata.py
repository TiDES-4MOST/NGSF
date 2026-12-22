import os
import csv
import glob
import numpy as np
from pathlib import Path
from astropy.io import ascii

import NGSF
from NGSF.params import Parameters, data

ngsf_path = next(
    Path(p) for p in NGSF.__path__
    if (Path(p) / "bank").is_dir()
)

def JD(mjd):
    return float(mjd) + 2400000.5

def list_folders(path):
    if path[-1] != '/':
        path=path+'/'

    folders=[]
    dirs=glob.glob(path+'*')
    for dir in dirs:
        if os.path.isdir(dir):
            folders.append(dir)

    return folders

class Metadata(object):

    def __init__(self):

        parameters = Parameters(data)

        mjd_max_brightness = '/NGSF/NGSF/mjd_of_maximum_brightness.csv'

        with open(mjd_max_brightness, mode='r') as inp:
            reader = csv.reader(inp)
            band_dictionary = {rows[0]:rows[2] for rows in reader}


        with open(mjd_max_brightness, mode='r') as inp:
            reader = csv.reader(inp)
            MJD_dictionary = {rows[0]:rows[1] for rows in reader}




        folders = [str(ngsf_path) + '/bank/original_resolution/sne/'+ x for x in parameters.temp_sn_tr]
        have_wiserep=[]
        no_wiserep=[]
        z_dic={}
        path_dic={}
        dictionary_all_trunc_objects ={}
        JD_dic={}
        coord_dic={}
        spec_file_dic={}
        inst_dic={}
        obs_date_dict={}
        shorhand_dict={}
        Type_dic={}
        subfolders=[]
        short_path_dict={}
        for folder in folders:
            print("\n========== TEMPLATE BANK DEBUG ==========")

            print("NGSF path:", ngsf_path)

            print("SN template parameters:", parameters.temp_sn_tr)

            print("Bank directory:", ngsf_path / "bank")

            print("Bank exists:", (ngsf_path / "bank").exists())

            print(
                "Original resolution exists:",
                (ngsf_path / "bank/original_resolution").exists()
                )

            print(
                "SN directory exists:",
                (ngsf_path / "bank/original_resolution/sne").exists()
                )

            print("Expected SN directories:")

            for folder in folders:
                print(folder, "EXISTS:", os.path.isdir(folder))

            print("==========================================\n")

            
            subs=list_folders(folder)
            
            print(f"\nCategory folder: {folder}")
            print(f"Number of SN subfolders: {len(subs)}")
            for sub in subs:
                print("  SN subfolder:", sub)
                subpath=sub
                idx=subpath.rfind('/')
                sub=subpath[(idx+1):]
                subfolders.append(subpath)
                idx2=subpath[0:idx].rfind('/')
                sn_type=subpath[idx2+1:idx]
                Type_dic[sub]=sn_type
                if os.path.exists(subpath+'/wiserep_spectra.csv'):
                    have_wiserep.append(subpath)
                    wise=ascii.read(subpath+'/wiserep_spectra.csv', format='csv')
                    print(
                        f"Category: {sn_type} | "
                        f"SN: {sub} | "
                        f"Found in band_dictionary: {sub in band_dictionary}"
                        f"Found in MJD_dictionary: {sub in MJD_dictionary}"
                        f"Rows in WISEREP: {len(wise)} | "
                        f"Ascii files: {len(wise['Ascii file'])}"
                    )
                    path_dic[sub]=subpath
                    z_dic[sub]=wise['Redshift'][0]
                    coord_dic[sub]=np.array(list(wise['Obj. RA','Obj. DEC'][0]))



                    JD_dic[sub]=np.array(wise['JD'][:])
                    obs_date_dict[sub]=np.array(wise['Obs-date'][:])
                    spec_file_dic[sub]=np.array(wise['Ascii file'][:])
                    inst_dic[sub]=np.array(wise['Instrument'][:])
                    lis=[]
                    for i,spec_file in enumerate(spec_file_dic[sub]):



                        if float(MJD_dictionary[sub]) == -1:

                            phase = 'u'

                        else:

                            phase = float(wise['JD'][i]) - JD(float(MJD_dictionary[sub]))

                            phase = round(phase,2)


                        if parameters.epoch_high == parameters.epoch_low:

                            band = band_dictionary[sub]

                            shorhand_dict[spec_file]=sn_type + '/' + sub + '/' + wise['Instrument'][i]+' phase-band : '+ str(phase) + str(band)

                            short_path_dict[shorhand_dict[spec_file]]=spec_file

                            dictionary_all_trunc_objects[spec_file] = str(ngsf_path) + '/bank/original_resolution/sne/' + sn_type +'/'+ sub + '/' + spec_file



                        else:

                            if phase!='u' and phase >= parameters.epoch_low and phase <= parameters.epoch_high:

                                band = band_dictionary[sub]

                                shorhand_dict[spec_file]=sn_type + '/' + sub + '/' + wise['Instrument'][i]+' phase-band : '+ str(phase) + str(band)

                                short_path_dict[shorhand_dict[spec_file]]=spec_file

                                dictionary_all_trunc_objects[spec_file] = str(ngsf_path) + '/bank/original_resolution/sne/' + sn_type +'/'+ sub + '/' + spec_file



                else:
                    no_wiserep.append(subpath)

        print("\n========== METADATA SELECTION ==========")
        print("Requested SN types:", len(parameters.temp_sn_tr))
        print("SN folders found:", len(folders))
        print("SN subfolders found:", len(subfolders))
        print("Subfolders with WISEREP:", len(have_wiserep))
        print("Subfolders without WISEREP:", len(no_wiserep))
        print("Spectra selected:", len(dictionary_all_trunc_objects))
        
        print("\nSelected spectra:")
        for filename, path in dictionary_all_trunc_objects.items():
            print(filename, "->", path)
        
        print("\nSubfolders without WISEREP:")
        for folder in no_wiserep:
            print(folder)
        
        print("========================================\n")
        self.shorhand_dict = shorhand_dict
        self.no_wiserep = no_wiserep
        self.dictionary_all_trunc_objects = dictionary_all_trunc_objects
