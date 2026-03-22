import ahocorasick


class ACTree:
    def __init__(self, term_list):
        self.automaton = ahocorasick.Automaton()
        self.term_list = list(term_list)
        for idx, term in enumerate(self.term_list):
            self.automaton.add_word(term, (idx, term))
        self.automaton.make_automaton()

    def search(self, query):
        return [(term, end_index - len(term) + 1, end_index) for end_index, (idx, term) in
                self.automaton.iter(query)]
