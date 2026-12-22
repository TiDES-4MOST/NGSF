
import os
import csv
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
    path = Path(path)

    if not path.is_dir():
        return []

    return sorted(
        [p for p in path.iterdir() if p.is_dir()]
    )


class Metadata(object):

    def __init__(self):

        parameters = Parameters(data)

        mjd_max_brightness = '/NGSF/NGSF/mjd_of_maximum_brightness.csv'

        # Load maximum brightness information
        with open(mjd_max_brightness, mode='r') as inp:
            reader = csv.reader(inp)
            band_dictionary = {
                rows[0]: rows[2] for rows in reader
            }

        with open(mjd_max_brightness, mode='r') as inp:
            reader = csv.reader(inp)
            MJD_dictionary = {
                rows[0]: rows[1] for rows in reader
            }

        # Build category folder paths
        sne_directory = (
            ngsf_path / "bank" / "original_resolution" / "sne"
        )

        folders = [
            sne_directory / x
            for x in parameters.temp_sn_tr
        ]

        # Metadata dictionaries
        have_wiserep = []
        no_wiserep = []

        z_dic = {}
        path_dic = {}
        dictionary_all_trunc_objects = {}
        JD_dic = {}
        coord_dic = {}
        spec_file_dic = {}
        inst_dic = {}
        obs_date_dict = {}
        shorhand_dict = {}
        Type_dic = {}
        subfolders = []
        short_path_dict = {}

        # =====================================================
        # TEMPLATE BANK DIAGNOSTICS
        # =====================================================

        print("\n========== TEMPLATE BANK DEBUG ==========")
        print("NGSF path:", ngsf_path)
        print("SN template parameters:", parameters.temp_sn_tr)
        print("Number of requested categories:", len(folders))
        print("Bank directory exists:", (ngsf_path / "bank").is_dir())
        print("Original resolution exists:",
              (ngsf_path / "bank" / "original_resolution").is_dir())
        print("SN directory exists:", sne_directory.is_dir())

        print("\nExpected SN category directories:")

        for category_path in folders:
            print(
                category_path,
                "EXISTS:",
                category_path.is_dir()
            )

        print("========================================\n")

        # =====================================================
        # PROCESS EACH CATEGORY AND SN
        # =====================================================

        for category_path in folders:

            sn_type = category_path.name

            print(f"\nProcessing category: {sn_type}")

            if not category_path.is_dir():
                print(
                    f"WARNING: Category directory does not exist: "
                    f"{category_path}"
                )
                continue

            subs = list_folders(category_path)

            print(f"Number of SN subfolders: {len(subs)}")

            for subpath in subs:

                sub = subpath.name

                subfolders.append(str(subpath))

                Type_dic[sub] = sn_type

                print(f"\n  Processing SN: {sn_type}/{sub}")

                wiserep_path = subpath / "wiserep_spectra.csv"

                if not wiserep_path.is_file():

                    no_wiserep.append(str(subpath))

                    print("  No WISEREP file found.")

                    continue

                have_wiserep.append(str(subpath))

                wise = ascii.read(
                    str(wiserep_path),
                    format='csv'
                )

                print(
                    f"  Found in band_dictionary: "
                    f"{sub in band_dictionary}"
                )

                print(
                    f"  Found in MJD_dictionary: "
                    f"{sub in MJD_dictionary}"
                )

                print(f"  Rows in WISEREP: {len(wise)}")

                # Check metadata keys before accessing dictionaries
                if sub not in band_dictionary:
                    print(
                        f"  WARNING: {sub} missing from "
                        f"band_dictionary. Skipping."
                    )
                    continue

                if sub not in MJD_dictionary:
                    print(
                        f"  WARNING: {sub} missing from "
                        f"MJD_dictionary. Skipping."
                    )
                    continue

                path_dic[sub] = str(subpath)

                z_dic[sub] = wise['Redshift'][0]

                coord_dic[sub] = np.array(
                    list(wise['Obj. RA', 'Obj. DEC'][0])
                )

                JD_dic[sub] = np.array(wise['JD'][:])

                obs_date_dict[sub] = np.array(
                    wise['Obs-date'][:]
                )

                spec_file_dic[sub] = np.array(
                    wise['Ascii file'][:]
                )

                inst_dic[sub] = np.array(
                    wise['Instrument'][:]
                )

                # Maximum brightness information
                mjd_max = float(MJD_dictionary[sub])
                band = band_dictionary[sub]

                # Process each spectrum
                for i, spec_file in enumerate(spec_file_dic[sub]):

                    if mjd_max == -1:

                        phase = 'u'

                    else:

                        phase = (
                            float(wise['JD'][i])
                            - JD(mjd_max)
                        )

                        phase = round(phase, 2)

                    # Select spectra
                    if parameters.epoch_high == parameters.epoch_low:

                        selected = True

                    else:

                        selected = (
                            phase != 'u'
                            and phase >= parameters.epoch_low
                            and phase <= parameters.epoch_high
                        )

                    if not selected:
                        continue

                    # Create metadata labels
                    shorthand = (
                        sn_type + '/'
                        + sub + '/'
                        + str(wise['Instrument'][i])
                        + ' phase-band : '
                        + str(phase)
                        + str(band)
                    )

                    shorhand_dict[spec_file] = shorthand

                    short_path_dict[shorthand] = spec_file

                    # Store original-resolution spectrum path
                    spectrum_path = subpath / str(spec_file)

                    dictionary_all_trunc_objects[
                        spec_file
                    ] = str(spectrum_path)

                    print(
                        f"  Selected: {spec_file} "
                        f"(phase={phase})"
                    )

        # =====================================================
        # FINAL METADATA SUMMARY
        # =====================================================

        print("\n========== METADATA SELECTION ==========")

        print(
            "Requested SN types:",
            len(parameters.temp_sn_tr)
        )

        print(
            "SN folders found:",
            sum(folder.is_dir() for folder in folders)
        )

        print(
            "SN subfolders found:",
            len(subfolders)
        )

        print(
            "Subfolders with WISEREP:",
            len(have_wiserep)
        )

        print(
            "Subfolders without WISEREP:",
            len(no_wiserep)
        )

        print(
            "Spectra selected:",
            len(dictionary_all_trunc_objects)
        )

        print("\nSelected spectra:")

        for filename, path in dictionary_all_trunc_objects.items():
            print(filename, "->", path)

        print("\nSubfolders without WISEREP:")

        for folder in no_wiserep:
            print(folder)

        print("========================================\n")

        # =====================================================
        # PUBLIC ATTRIBUTES
        # =====================================================

        self.shorhand_dict = shorhand_dict
        self.no_wiserep = no_wiserep
        self.dictionary_all_trunc_objects = (
            dictionary_all_trunc_objects
        )
