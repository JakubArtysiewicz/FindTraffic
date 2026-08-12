import time
from collections import deque

import numpy as np


class GlobalIdManager:

    def __init__(
        self,
        similarity_threshold=0.75,
        max_embeddings=20,
        embedding_interval=0.5,
        max_person_age=30.0
    ):

        self.similarity_threshold = similarity_threshold
        self.max_embeddings = max_embeddings
        self.embedding_interval = embedding_interval
        self.max_person_age = max_person_age

        # Następny dostępny Global ID
        self.next_global_id = 1

        # ------------------------------------------
        # GLOBAL PERSONS
        #
        # global_id -> dane osoby
        # ------------------------------------------

        self.persons = {}

    # ==================================================
    # COSINE SIMILARITY
    # ==================================================

    @staticmethod
    def cosine_similarity(a, b):

        a = np.asarray(
            a,
            dtype=np.float32
        )

        b = np.asarray(
            b,
            dtype=np.float32
        )

        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return float(
            np.dot(a, b)
            / (norm_a * norm_b)
        )

    # ==================================================
    # ZNAJDŹ NAJBARDZIEJ PODOBNĄ OSOBĘ
    # ==================================================

    def find_best_match(self, embedding):

        best_global_id = None
        best_similarity = -1.0

        # ------------------------------------------
        # Przechodzimy po GLOBAL ID
        # ------------------------------------------

        for global_id, person in self.persons.items():

            # --------------------------------------
            # Każda osoba ma własne embeddingi
            # --------------------------------------

            for old_embedding in person["embeddings"]:

                similarity = self.cosine_similarity(
                    embedding,
                    old_embedding
                )

                if similarity > best_similarity:

                    best_similarity = similarity

                    best_global_id = global_id

        return (
            best_global_id,
            best_similarity
        )

    # ==================================================
    # UTWÓRZ NOWE GLOBAL ID
    # ==================================================

    def create_person(
        self,
        camera_id,
        local_id,
        embedding
    ):

        global_id = self.next_global_id

        self.next_global_id += 1

        now = time.time()

        # ------------------------------------------
        # Tworzymy osobę
        # ------------------------------------------

        self.persons[global_id] = {

            # maksymalnie max_embeddings
            "embeddings": deque(
                [embedding],
                maxlen=self.max_embeddings
            ),

            # ostatnia obserwacja
            "last_seen": now,

            # kiedy dodano ostatni embedding
            "last_embedding_time": now,

            # historia tracków
            #
            # np.
            #
            # {
            #     0: {1, 2, 7},
            #     2: {1, 4}
            # }
            #
            "tracks": {
                camera_id: {local_id}
            }
        }

        print(
            f"[GLOBAL] NEW | "
            f"global={global_id} | "
            f"camera={camera_id} | "
            f"local={local_id}"
        )

        return global_id

    # ==================================================
    # AKTUALIZUJ ISTNIEJĄCĄ OSOBĘ
    # ==================================================

    def update_person(
        self,
        global_id,
        camera_id,
        local_id,
        embedding
    ):

        person = self.persons[global_id]

        now = time.time()

        # ------------------------------------------
        # Aktualizacja czasu
        # ------------------------------------------

        person["last_seen"] = now

        # ------------------------------------------
        # Zapamiętujemy local track
        #
        # TYLKO INFORMACYJNIE
        #
        # NIE SŁUŻY DO IDENTYFIKACJI
        # ------------------------------------------

        if camera_id not in person["tracks"]:

            person["tracks"][camera_id] = set()

        person["tracks"][camera_id].add(
            local_id
        )

        # ------------------------------------------
        # Czy dodawać nowy embedding?
        # ------------------------------------------

        if (
            now
            - person["last_embedding_time"]
            >= self.embedding_interval
        ):

            person["embeddings"].append(
                embedding
            )

            person["last_embedding_time"] = now

        return global_id

    # ==================================================
    # GŁÓWNA FUNKCJA
    # ==================================================

    def get_global_id(
        self,
        camera_id,
        local_id,
        embedding
    ):

        # ------------------------------------------
        # WAŻNE:
        #
        # local_id NIE MA ŻADNEGO WPŁYWU
        # NA WYBÓR GLOBAL ID.
        #
        # Używamy go tylko do informacji/debug.
        # ------------------------------------------

        best_global_id, similarity = (
            self.find_best_match(
                embedding
            )
        )

        # ------------------------------------------
        # DEBUG
        # ------------------------------------------

        print(
            f"[GLOBAL] CHECK | "
            f"camera={camera_id} | "
            f"local={local_id} | "
            f"best_global={best_global_id} | "
            f"similarity={similarity:.4f}"
        )

        # ------------------------------------------
        # ZNALEZIONO ISTNIEJĄCĄ OSOBĘ
        # ------------------------------------------

        if (
            best_global_id is not None
            and similarity
            >= self.similarity_threshold
        ):

            print(
                f"[GLOBAL] MATCH | "
                f"camera={camera_id} | "
                f"local={local_id} | "
                f"global={best_global_id} | "
                f"similarity={similarity:.4f}"
            )

            return self.update_person(
                global_id=best_global_id,
                camera_id=camera_id,
                local_id=local_id,
                embedding=embedding
            )

        # ------------------------------------------
        # NIE ZNALEZIONO
        #
        # Tworzymy nową osobę
        # ------------------------------------------

        return self.create_person(
            camera_id=camera_id,
            local_id=local_id,
            embedding=embedding
        )

    # ==================================================
    # CLEANUP STARYCH OSÓB
    # ==================================================

    def cleanup(self):

        now = time.time()

        to_remove = []

        for global_id, person in self.persons.items():

            age = (
                now
                - person["last_seen"]
            )

            if age > self.max_person_age:

                to_remove.append(
                    global_id
                )

        for global_id in to_remove:

            del self.persons[
                global_id
            ]

            print(
                f"[GLOBAL] REMOVE | "
                f"global={global_id}"
            )

    # ==================================================
    # STATUS
    # ==================================================

    def print_status(self):

        print(
            "\n========== GLOBAL STATUS =========="
        )

        for global_id, person in self.persons.items():

            tracks = person["tracks"]

            print(
                f"GLOBAL={global_id} | "
                f"embeddings="
                f"{len(person['embeddings'])} | "
                f"tracks={tracks}"
            )

        print(
            "===================================\n"
        )