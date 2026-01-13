#include <iostream>
#include <stdio.h>

using namespace std;

enum AssignmentType{
    A,
    B,
    C
};

enum MoodType{
    good,
    neutral,
    bad
};

const double kEmissionProbabilities[][3]={
    {0.7,0.2,0.1},
    {0.3,0.4,0.3},
    {0,0.1,0.9}
};

const double kTransitionProbabilities[][3]={
    {0.2,0.3,0.5},
    {0.2,0.2,0.6},
    {0,0.2,0.8}
};

const int kObservationCount=5;

const int kObservations[]={
    AssignmentType::A,
    AssignmentType::C,
    AssignmentType::B,
    AssignmentType::A,
    AssignmentType::C
};

int main(){
    double viterbi_table[kObservationCount][3];
    int viterbi_pointers[kObservationCount][3];
    for(int i=0;i<3;i++){
        viterbi_pointers[0][i]=-1;
    }
    for(int mood=0;mood<3;mood++){
        viterbi_table[0][mood]=1.0/3.0*kEmissionProbabilities[mood][kObservations[0]];
    }

    for(int i=0;i<kObservationCount-1;i++){
        for(int mood=0;mood<3;mood++){
            double max=0;
            for(int pre_mood=0;pre_mood<3;pre_mood++){
                double temp=viterbi_table[i][pre_mood]*kTransitionProbabilities[pre_mood][mood];
                if(temp>max){
                    viterbi_pointers[i+1][mood]=pre_mood;
                    max=temp;
                }
            }
            viterbi_table[i+1][mood]=kEmissionProbabilities[mood][kObservations[i+1]]*max;
        }
    }

    for (int i=0;i<kObservationCount;i++){
        for(int mood=0;mood<3;mood++){
            printf("%.8lf\t",viterbi_table[i][mood]);
        }
        printf("\n");
    }

    for (int i=0;i<kObservationCount;i++){
        for(int mood=0;mood<3;mood++){
            printf("%9d",viterbi_pointers[i][mood]);
        }
        printf("\n");
    }

    return 0;
}