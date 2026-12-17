

import os
import csv
import json
import time


class ExperimentLogger:


    def __init__(
        self,
        output_dir="output"
    ):


        self.output_dir=output_dir


        os.makedirs(
            output_dir,
            exist_ok=True
        )


        self.records=[]


        self.start_time=time.time()


    def add(
        self,
        **kwargs
    ):


        kwargs["time"] = (
            time.time()
            -
            self.start_time
        )


        self.records.append(
            kwargs
        )


    def save_json(
        self,
        name="experiment_results.json"
    ):


        path=os.path.join(
            self.output_dir,
            name
        )


        with open(
            path,
            "w"
        ) as f:


            json.dump(
                self.records,
                f,
                indent=4
            )


    def save_csv(
        self,
        name="pruning_table.csv"
    ):


        if len(self.records)==0:
            return


        path=os.path.join(
            self.output_dir,
            name
        )


        keys=list(
            self.records[0].keys()
        )


        with open(
            path,
            "w",
            newline=""
        ) as f:


            writer=csv.DictWriter(
                f,
                fieldnames=keys
            )


            writer.writeheader()


            writer.writerows(
                self.records
            )


    def summary(self):


        print(
            "\n========== PAPER TABLE =========="
        )


        print(
            f"{'Stage':<10}"
            f"{'Method':<12}"
            f"{'Rate':<10}"
            f"{'Loss':<12}"
            f"{'Aval':<10}"
            f"{'lnC':<10}"
            f"{'Reward':<10}"
        )


        for r in self.records:


            print(

                f"{r.get('stage',''):<10}"

                f"{r.get('method',''):<12}"

                f"{r.get('rate',0):<10.2f}"

                f"{r.get('loss',0):<12.4f}"

                f"{r.get('Aval',0):<10.4f}"

                f"{r.get('lnC',0):<10.4f}"

                f"{r.get('reward',0):<10.4f}"

            )